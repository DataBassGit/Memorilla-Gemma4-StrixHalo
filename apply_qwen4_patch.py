import argparse
import dataclasses
import gc
import glob
import importlib.util
import itertools
import json
import math
import os
import re
import signal
import struct
import sys
import time
import types

# Guard against broken user-site torchaudio .pyd binaries on Windows before importing transformers
try:
    import torchaudio  # noqa: F401
except (ImportError, OSError):
    _orig_find_spec = importlib.util.find_spec

    def _safe_find_spec(name, *args, **kwargs):
        if name == "torchaudio" or name.startswith("torchaudio."):
            return None
        return _orig_find_spec(name, *args, **kwargs)

    importlib.util.find_spec = _safe_find_spec

import torch
import torch.nn as nn
import transformers.dynamic_module_utils as _dmu
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen4_moe import Qwen4MoeForCausalLM
import transformers.models.qwen4_moe.modeling_qwen4_moe as _qwen4_mod

QWEN4_HIDDEN_SIZE = 2048
QWEN4_DEFAULT_REVISION = os.environ.get("MEMORILLA_QWEN4_REVISION", "v1.4")

# Bypass static import scan for SGLang-only lazy `xgrammar` import in tokenization_qwen4.py
if not getattr(_dmu, "_qwen4_xgrammar_patched", False):
    _orig_get_imports = _dmu.get_imports

    def _filtered_get_imports(filename):
        return [mod for mod in _orig_get_imports(filename) if mod != "xgrammar"]

    _dmu.get_imports = _filtered_get_imports
    _dmu._qwen4_xgrammar_patched = True


def _is_qwen4_name(name_or_path) -> bool:
    return "qwen4" in str(name_or_path).lower()


def _resolve_revision(name_or_path, kwargs: dict) -> str | None:
    if kwargs.get("revision") is not None:
        return kwargs["revision"]
    if os.path.isdir(str(name_or_path)):
        return None
    if "unbound" in str(name_or_path).lower():
        return QWEN4_DEFAULT_REVISION
    return None


def _alias_qwen4_text_config_attrs(config):
    config.use_cache = False
    if hasattr(config, "text_config"):
        tcfg = config.text_config
        tcfg.output_router_logits = False
        tcfg.use_cache = False
        for attr in ("hidden_size", "vocab_size", "num_hidden_layers", "eos_token_id", "pad_token_id"):
            if not hasattr(config, attr) and hasattr(tcfg, attr):
                setattr(config, attr, getattr(tcfg, attr))
    return config


class PackedInt4ExpertParameter(nn.Module):
    """
    Stores a 3D MoE expert tensor `[num_experts, out_dim, in_dim]` in split-half packed 4-bit
    `uint8` + `bfloat16` group scales (`group_size=64`). Supports direct streaming per-expert
    packing straight into the target GPU buffer without materializing a full BF16 layer.
    """

    def __init__(self, num_experts: int, out_dim: int, in_dim: int, group_size: int = 64, device: str | torch.device = "cpu"):
        super().__init__()
        if in_dim % group_size != 0 or (group_size % 2 != 0):
            raise ValueError(f"in_dim ({in_dim}) must be divisible by even group_size ({group_size})")
        self.shape = (num_experts, out_dim, in_dim)
        self.group_size = group_size
        half_group = group_size // 2
        num_groups = in_dim // group_size
        self.register_buffer(
            "packed_weight",
            torch.empty((num_experts, out_dim, num_groups, half_group), dtype=torch.uint8, device=device),
            persistent=False,
        )
        self.register_buffer(
            "scales",
            torch.empty((num_experts, out_dim, num_groups), dtype=torch.bfloat16, device=device),
            persistent=False,
        )

    @torch.no_grad()
    def pack_and_store_2d(self, expert_idx: int, w_2d_f32: torch.Tensor, row_start: int = 0) -> None:
        rows, in_dim = w_2d_f32.shape
        gs = self.group_size
        half_g = gs // 2
        w_grouped = w_2d_f32.view(rows, in_dim // gs, gs)
        scales = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        q_uint4 = (torch.clamp(torch.round(w_grouped / scales), -8.0, 7.0).to(torch.int8) + 8).to(torch.uint8)
        packed = (q_uint4[..., half_g:] << 4) | (q_uint4[..., :half_g] & 0x0F)
        row_end = row_start + rows
        self.packed_weight[expert_idx, row_start:row_end].copy_(packed, non_blocking=False)
        self.scales[expert_idx, row_start:row_end].copy_(scales.squeeze(-1).to(torch.bfloat16), non_blocking=False)

    @property
    def device(self) -> torch.device:
        return self.packed_weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.scales.dtype

    def __getitem__(self, expert_idx) -> torch.Tensor:
        if isinstance(expert_idx, torch.Tensor) and expert_idx.ndim == 0:
            expert_idx = int(expert_idx.item())
        packed_slice = self.packed_weight[expert_idx]
        scales_slice = self.scales[expert_idx].unsqueeze(-1)
        half_group = self.group_size // 2
        out = torch.empty(
            (*packed_slice.shape[:-1], self.group_size),
            dtype=torch.bfloat16,
            device=packed_slice.device,
        )
        out[..., :half_group] = ((packed_slice & 0x0F).to(torch.bfloat16) - 8.0) * scales_slice
        out[..., half_group:] = ((packed_slice >> 4).to(torch.bfloat16) - 8.0) * scales_slice
        return out.flatten(-2)


def _int4_experts_forward(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    if top_k_index.is_floating_point():
        top_k_index, top_k_weights = top_k_weights, top_k_index

    orig_shape = hidden_states.shape
    hidden_flat = hidden_states.reshape(-1, orig_shape[-1])
    H = hidden_flat.shape[-1]
    top_k = top_k_index.shape[-1]
    flat_expert_ids = top_k_index.reshape(-1).long()
    flat_weights = top_k_weights.reshape(-1).to(hidden_flat.dtype)
    act_fn = getattr(self, "act_fn", torch.nn.functional.silu)

    with torch.no_grad():
        active_experts, inv_idx, counts = torch.unique(
            flat_expert_ids, sorted=True, return_inverse=True, return_counts=True
        )
        perm = torch.argsort(inv_idx)
        sorted_token_idx = torch.div(perm, top_k, rounding_mode="floor")
        sorted_inv = inv_idx[perm]
        ends = torch.cumsum(counts, dim=0)
        starts = ends - counts
        pos_in_expert = torch.arange(perm.numel(), device=perm.device) - starts[sorted_inv]
        E_active = active_experts.numel()
        starts_cpu = starts.tolist()
        ends_cpu = ends.tolist()
        counts_cpu = counts.tolist()

    final_hidden_states = torch.zeros_like(hidden_flat)
    EXPERT_CHUNK = 32

    for start_e in range(0, E_active, EXPERT_CHUNK):
        end_e = min(start_e + EXPERT_CHUNK, E_active)
        chunk_experts = active_experts[start_e:end_e]
        C_e = end_e - start_e

        token_start = starts_cpu[start_e]
        token_end = ends_cpu[end_e - 1]
        chunk_max_count = max(counts_cpu[start_e:end_e])

        chunk_token_idx = sorted_token_idx[token_start:token_end]
        chunk_inv = sorted_inv[token_start:token_end] - start_e
        chunk_pos = pos_in_expert[token_start:token_end]
        chunk_w = flat_weights[perm[token_start:token_end]].unsqueeze(-1)

        padded_x = hidden_flat.new_zeros((C_e, chunk_max_count, H))
        padded_x[chunk_inv, chunk_pos] = hidden_flat[chunk_token_idx]

        gate_up_w = self.gate_up_proj[chunk_experts].to(hidden_flat.dtype)
        gate_up_out = torch.bmm(padded_x, gate_up_w.transpose(-1, -2))
        del gate_up_w, padded_x
        gate, up = gate_up_out.chunk(2, dim=-1)
        hidden_mid = act_fn(gate) * up
        del gate_up_out, gate, up

        down_w = self.down_proj[chunk_experts].to(hidden_flat.dtype)
        down_out = torch.bmm(hidden_mid, down_w.transpose(-1, -2))
        del down_w, hidden_mid

        valid_out = down_out[chunk_inv, chunk_pos] * chunk_w
        del down_out
        final_hidden_states.index_add_(0, chunk_token_idx, valid_out.to(final_hidden_states.dtype))
        del valid_out

    return final_hidden_states.reshape(orig_shape)


class FP8CPUShardedEmbedding(nn.Module):
    """
    Keeps Qwen4's 20.5B-param Layer-1 PLE n-gram table (~20.5 GB in float8_e4m3fn) pinned on CPU RAM.
    Overrides `_apply` so `model.to("cuda:0")` never transfers the table to VRAM.
    Handles scalar, per-row, or per-channel `weight_scale` tensors automatically.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, storage_dtype: torch.dtype = torch.float8_e4m3fn):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.storage_dtype = storage_dtype
        self.weight = torch.empty((num_embeddings, embedding_dim), dtype=storage_dtype, device="cpu")
        self.weight_scale_tensor: torch.Tensor | None = None
        self.weight_scale_scalar: float = 1.0

    def set_scale(self, scale_tensor: torch.Tensor) -> None:
        s = scale_tensor.detach().to(device="cpu", dtype=torch.float32)
        if s.numel() == 1:
            self.weight_scale_scalar = float(s.item())
            self.weight_scale_tensor = None
        else:
            self.weight_scale_tensor = s

    def _apply(self, fn, recurse=True):
        return self

    @torch.no_grad()
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        cpu_idx = indices.to("cpu", non_blocking=False)
        raw = self.weight[cpu_idx]
        if self.storage_dtype != torch.float8_e4m3fn:
            return raw.to(torch.bfloat16)
        out_f32 = raw.to(torch.float32)
        if self.weight_scale_tensor is None:
            return (out_f32 * self.weight_scale_scalar).to(torch.bfloat16)
        s = self.weight_scale_tensor
        if s.shape[0] == self.num_embeddings:
            gathered_s = s[cpu_idx]
            if gathered_s.ndim == out_f32.ndim - 1:
                gathered_s = gathered_s.unsqueeze(-1)
            elif gathered_s.shape[-1] != self.embedding_dim and self.embedding_dim % gathered_s.shape[-1] == 0:
                gathered_s = gathered_s.repeat_interleave(self.embedding_dim // gathered_s.shape[-1], dim=-1)
            return (out_f32 * gathered_s).to(torch.bfloat16)
        return (out_f32 * s).to(torch.bfloat16)


def _dequant_block128_fp8(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    w_f32 = w_fp8.to(torch.float32)
    s_f32 = scale_inv.to(torch.float32)
    if s_f32.ndim == 0 or s_f32.numel() == 1:
        return w_f32.mul_(float(s_f32.item()))
    rows, cols = w_f32.shape
    block_r = math.ceil(rows / s_f32.shape[0])
    block_c = math.ceil(cols / s_f32.shape[1])
    s_exp = s_f32.repeat_interleave(block_r, dim=0).repeat_interleave(block_c, dim=1)[:rows, :cols]
    return w_f32.mul_(s_exp)


def _assign_module_tensor(root: nn.Module, full_name: str, tensor: torch.Tensor) -> None:
    parts = full_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]
    if leaf in parent._parameters:
        parent._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in parent._buffers:
        parent._buffers[leaf] = tensor
    else:
        setattr(parent, leaf, tensor)


def _get_meta_tensor(root: nn.Module, full_name: str) -> torch.Tensor | None:
    parts = full_name.split(".")
    parent = root
    for p in parts[:-1]:
        if not hasattr(parent, p):
            return None
        parent = getattr(parent, p)
    leaf = parts[-1]
    if leaf in parent._parameters:
        return parent._parameters[leaf]
    if leaf in parent._buffers:
        return parent._buffers[leaf]
    return None


def _patch_qwen4_gdn_autocast_guard() -> None:
    if getattr(_qwen4_mod, "_qwen4_gdn_autocast_guarded", False):
        return
    orig_gdn = getattr(_qwen4_mod, "torch_chunk_gated_delta_rule", None)
    if orig_gdn is None:
        return

    def _guarded_chunk_gdn(*args, **kwargs):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return orig_gdn(*args, **kwargs)

    _qwen4_mod.torch_chunk_gated_delta_rule = _guarded_chunk_gdn
    _qwen4_mod._qwen4_gdn_autocast_guarded = True
    print("[Qwen4Patch] Installed Gated DeltaNet FP32 autocast guard (#52020).")


def load_qwen4_text_decoder(
    model_name_or_path: str = "nokeepai/Qwen4-35B-A3B-Unbound-FP8",
    attn_implementation: str = "sdpa",
    torch_dtype: torch.dtype = torch.bfloat16,
    int4_experts: bool = True,
    **kwargs,
):
    _patch_qwen4_gdn_autocast_guard()

    target_device = kwargs.pop("device_map", "cuda:0" if torch.cuda.is_available() else "cpu")
    if target_device == "auto":
        target_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    target_device = torch.device(target_device)
    cache_dir = kwargs.get("cache_dir")
    revision = _resolve_revision(model_name_or_path, kwargs)

    full_cfg = AutoConfig.from_pretrained(model_name_or_path, revision=revision, cache_dir=cache_dir)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg.use_cache = False
    text_cfg.output_router_logits = False
    text_cfg._experts_implementation = "eager"
    text_cfg._attn_implementation = attn_implementation
    if hasattr(text_cfg, "quantization_config"):
        text_cfg.quantization_config = None

    t0 = time.monotonic()
    print(f"[Qwen4Patch] Building Qwen4MoeForCausalLM on meta device ({model_name_or_path}, rev={revision})...")
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    is_local = os.path.isdir(str(model_name_or_path))
    if is_local:
        idx_path = os.path.join(model_name_or_path, "model.safetensors.index.json")
    else:
        idx_path = hf_hub_download(
            model_name_or_path, "model.safetensors.index.json", revision=revision, cache_dir=cache_dir
        )
    with open(idx_path, "r", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    def _is_text_key(k: str) -> bool:
        return k.startswith("model.language_model.") or k == "lm_head.weight" or (
            k.startswith("model.") and not k.startswith("model.visual.")
        )

    text_weight_map = {k: v for k, v in weight_map.items() if _is_text_key(k)}
    needed_shards = sorted(set(text_weight_map.values()))
    print(
        f"[Qwen4Patch] Streaming {len(text_weight_map)}/{len(weight_map)} text keys across "
        f"{len(needed_shards)} shards (skipping visual + MTP)..."
    )

    expert_modules: dict[int, nn.Module] = {}
    for layer_idx, layer in enumerate(model.model.layers):
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        if experts is not None and experts.__class__.__name__ == "Qwen4MoeTextExperts":
            expert_modules[layer_idx] = experts
            if int4_experts:
                delattr(experts, "gate_up_proj")
                delattr(experts, "down_proj")
                experts.gate_up_proj = PackedInt4ExpertParameter(
                    text_cfg.num_experts,
                    2 * text_cfg.moe_intermediate_size,
                    text_cfg.hidden_size,
                    group_size=64,
                    device=target_device,
                )
                experts.down_proj = PackedInt4ExpertParameter(
                    text_cfg.num_experts,
                    text_cfg.hidden_size,
                    text_cfg.moe_intermediate_size,
                    group_size=64,
                    device=target_device,
                )
                experts.forward = types.MethodType(_int4_experts_forward, experts)

    ple_emb_holders: dict[int, FP8CPUShardedEmbedding] = {}
    ple_shard_offsets: dict[tuple[int, int], int] = {}
    ple_shard_re = re.compile(r"^(?:model\.language_model|model)\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
    ple_scale_re = re.compile(r"^(?:model\.language_model|model)\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.weight_scale$")
    expert_re = re.compile(
        r"^(?:model\.language_model|model)\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
    )

    shard_paths: dict[str, str] = {}
    for shard_name in needed_shards:
        if is_local:
            shard_paths[shard_name] = os.path.join(model_name_or_path, shard_name)
        else:
            shard_paths[shard_name] = hf_hub_download(
                model_name_or_path, shard_name, revision=revision, cache_dir=cache_dir
            )

    ple_shards_by_layer: dict[int, list[tuple[int, str, str]]] = {}
    for k, shard_name in text_weight_map.items():
        m = ple_shard_re.match(k)
        if m:
            ple_shards_by_layer.setdefault(int(m.group(1)), []).append((int(m.group(2)), k, shard_name))

    for layer_idx, items in ple_shards_by_layer.items():
        items.sort(key=lambda x: x[0])
        offset = 0
        detected_dtype = torch.float8_e4m3fn
        emb_dim = 128
        for shard_idx, k, shard_name in items:
            with safe_open(shard_paths[shard_name], framework="pt", device="cpu") as sf:
                sl = sf.get_slice(k)
                shape = sl.get_shape()
                if shard_idx == 0:
                    detected_dtype = sl[:1].dtype
                    emb_dim = shape[1]
            ple_shard_offsets[(layer_idx, shard_idx)] = offset
            offset += shape[0]
        holder = FP8CPUShardedEmbedding(offset, emb_dim, storage_dtype=detected_dtype)
        ple_emb_holders[layer_idx] = holder
        model.model.layers[layer_idx].ple.ple_embedding.ngram_embedding = holder
        gb = (offset * emb_dim * holder.weight.element_size()) / (1024**3)
        print(f"[Qwen4Patch] Allocated CPU PLE table for layer {layer_idx}: {offset}x{emb_dim} {detected_dtype} ({gb:.2f} GB RAM)")

    pending_experts: dict[tuple[int, int, str], dict[str, torch.Tensor]] = {}
    pending_dense_fp8: dict[str, dict[str, torch.Tensor]] = {}
    has_scale_inv = {k[:-len(".weight_scale_inv")] for k in text_weight_map if k.endswith(".weight_scale_inv")}
    experts_packed = 0
    dense_loaded = 0
    sample_expert_std: float | None = None

    def _commit_expert(l_idx: int, e_idx: int, proj: str, w_f32: torch.Tensor) -> None:
        nonlocal experts_packed, sample_expert_std
        if sample_expert_std is None:
            sample_expert_std = float(w_f32.std().item())
        exp_mod = expert_modules[l_idx]
        if proj == "gate_proj":
            exp_mod.gate_up_proj.pack_and_store_2d(e_idx, w_f32, row_start=0)
        elif proj == "up_proj":
            exp_mod.gate_up_proj.pack_and_store_2d(e_idx, w_f32, row_start=text_cfg.moe_intermediate_size)
        elif proj == "down_proj":
            exp_mod.down_proj.pack_and_store_2d(e_idx, w_f32, row_start=0)
        experts_packed += 1

    for s_idx, shard_name in enumerate(needed_shards, start=1):
        with safe_open(shard_paths[shard_name], framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k not in text_weight_map:
                    continue

                m_ple = ple_shard_re.match(k)
                if m_ple:
                    l_idx, sh_idx = int(m_ple.group(1)), int(m_ple.group(2))
                    holder = ple_emb_holders[l_idx]
                    off = ple_shard_offsets[(l_idx, sh_idx)]
                    t = sf.get_tensor(k)
                    holder.weight[off : off + t.shape[0]].copy_(t)
                    del t
                    continue

                m_ps = ple_scale_re.match(k)
                if m_ps:
                    l_idx = int(m_ps.group(1))
                    t = sf.get_tensor(k)
                    ple_emb_holders[l_idx].set_scale(t)
                    print(f"[Qwen4Patch] Loaded PLE layer {l_idx} weight_scale: shape={tuple(t.shape)}, dtype={t.dtype}")
                    del t
                    continue

                m_exp = expert_re.match(k)
                if m_exp and int4_experts:
                    l_idx, e_idx, proj, kind = int(m_exp.group(1)), int(m_exp.group(2)), m_exp.group(3), m_exp.group(4)
                    base_prefix = k.rsplit(".", 1)[0]
                    t = sf.get_tensor(k)
                    if base_prefix in has_scale_inv:
                        slot = pending_experts.setdefault((l_idx, e_idx, proj), {})
                        slot[kind] = t
                        if "weight" in slot and "weight_scale_inv" in slot:
                            w_f32 = _dequant_block128_fp8(slot["weight"], slot["weight_scale_inv"])
                            del pending_experts[(l_idx, e_idx, proj)]
                            _commit_expert(l_idx, e_idx, proj, w_f32)
                            del w_f32
                    else:
                        _commit_expert(l_idx, e_idx, proj, t.float())
                        del t
                    continue

                # Dense weight / buffer (handles optional FP8 dense tensors too)
                base_prefix, leaf_kind = (k.rsplit(".", 1) if "." in k else (k, ""))
                if base_prefix in has_scale_inv and leaf_kind in ("weight", "weight_scale_inv"):
                    dst_key = "model." + (base_prefix + ".weight")[len("model.language_model."):] if base_prefix.startswith("model.language_model.") else (base_prefix + ".weight")
                    if _get_meta_tensor(model, dst_key) is None:
                        continue
                    slot = pending_dense_fp8.setdefault(dst_key, {})
                    slot[leaf_kind] = sf.get_tensor(k)
                    if "weight" in slot and "weight_scale_inv" in slot:
                        w_bf16 = _dequant_block128_fp8(slot["weight"], slot["weight_scale_inv"]).to(device=target_device, dtype=torch_dtype)
                        del pending_dense_fp8[dst_key]
                        _assign_module_tensor(model, dst_key, w_bf16)
                        dense_loaded += 1
                    continue

                if k.endswith(".weight_scale_inv"):
                    continue
                dst_key = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
                meta_t = _get_meta_tensor(model, dst_key)
                if meta_t is None:
                    continue
                t = sf.get_tensor(k)
                if t.is_floating_point():
                    dst_dtype = t.dtype if t.dtype == torch.float32 else torch_dtype
                    t = t.to(device=target_device, dtype=dst_dtype)
                else:
                    t = t.to(device=target_device)
                _assign_module_tensor(model, dst_key, t)
                dense_loaded += 1

        if s_idx % 5 == 0 or s_idx == len(needed_shards):
            vram_gb = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            print(
                f"[Qwen4Patch] Shard {s_idx:2d}/{len(needed_shards)} | dense={dense_loaded} | "
                f"experts_packed={experts_packed} | VRAM={vram_gb:.2f} GB | {time.monotonic() - t0:.1f}s"
            )
        gc.collect()

    if pending_experts or pending_dense_fp8:
        raise RuntimeError(f"Unmatched FP8 tensors remaining: experts={len(pending_experts)}, dense={len(pending_dense_fp8)}")
    if sample_expert_std is not None:
        print(f"[Qwen4Patch] Sample dequantized expert weight std = {sample_expert_std:.5f} (expected ~0.01-0.05)")

    if model.lm_head.weight.device.type == "meta" and getattr(text_cfg, "tie_word_embeddings", False):
        model.lm_head.weight = model.model.embed_tokens.weight

    if hasattr(model.model, "rotary_emb"):
        rot_cls = type(model.model.rotary_emb)
        model.model.rotary_emb = rot_cls(config=text_cfg).to(target_device)

    leftover_meta = [
        n for n, t in itertools.chain(model.named_parameters(), model.named_buffers()) if t.device.type == "meta"
    ]
    if leftover_meta:
        raise RuntimeError(f"Unmaterialized meta tensors after streaming load: {leftover_meta[:10]}")

    # Fix HF #51927: cast Qwen4MoeTextPLELayer output back to hidden_states.dtype (BF16)
    for module in model.modules():
        if module.__class__.__name__ == "Qwen4MoeTextPLELayer":
            orig_ple_fwd = module.forward

            def _bf16_ple_fwd(_self, hidden_states, *p_args, _orig=orig_ple_fwd, **p_kwargs):
                out = _orig(hidden_states, *p_args, **p_kwargs)
                return out.to(hidden_states.dtype) if out.dtype != hidden_states.dtype else out

            module.forward = types.MethodType(_bf16_ple_fwd, module)

    # Every-layer gradient checkpointing on Qwen4MoeTextDecoderLayer
    ckpt_every_n = int(os.environ.get("MEMORILLA_CKPT_EVERY_N_LAYERS", "1"))
    layer_idx = 0
    for module in model.modules():
        if module.__class__.__name__ == "Qwen4MoeTextDecoderLayer":
            orig_layer_fwd = module.forward
            should_ckpt = (ckpt_every_n > 0) and (layer_idx % ckpt_every_n == 0)
            layer_idx += 1

            def _ckpt_layer_fwd(_self, *l_args, _orig=orig_layer_fwd, _do_ckpt=should_ckpt, **l_kwargs):
                if torch.is_grad_enabled():
                    l_kwargs["cache"] = None
                    l_kwargs.pop("past_key_values", None)
                    l_kwargs.pop("past_key_value", None)
                    hs = l_args[0] if len(l_args) > 0 else l_kwargs.get("hidden_states")
                    if _do_ckpt and isinstance(hs, torch.Tensor) and hs.requires_grad:
                        return torch.utils.checkpoint.checkpoint(_orig, *l_args, use_reentrant=False, **l_kwargs)
                return _orig(*l_args, **l_kwargs)

            module.forward = types.MethodType(_ckpt_layer_fwd, module)

    # Chunked answer-only lm_head cross-entropy (128-token chunks) + automatic ple_input_ids forwarding
    orig_model_fwd = model.forward

    def _chunked_loss_forward(self, *f_args, **f_kwargs):
        if f_kwargs.get("ple_input_ids") is None and f_kwargs.get("inputs_embeds") is not None:
            active_ple = getattr(self, "_active_ple_input_ids", None)
            if active_ple is not None:
                f_kwargs = dict(f_kwargs)
                f_kwargs["ple_input_ids"] = active_ple

        labels = f_kwargs.get("labels")
        backbone = getattr(self, "model", None)
        lm_head = getattr(self, "lm_head", None)
        if labels is None or backbone is None or lm_head is None:
            return orig_model_fwd(*f_args, **f_kwargs)

        b_kwargs = dict(f_kwargs)
        b_kwargs.pop("labels", None)
        b_kwargs["use_cache"] = False
        b_kwargs["return_dict"] = True

        hidden_states = backbone(*f_args, **b_kwargs)[0]
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
        shift_labels = labels[..., 1:].reshape(-1)
        valid_mask = shift_labels != -100

        if valid_mask.any():
            valid_hidden = shift_hidden[valid_mask]
            valid_labels = shift_labels[valid_mask]
            total_loss = hidden_states.new_zeros((), dtype=torch.float32)

            def _chunk_ce(h_chunk: torch.Tensor, l_chunk: torch.Tensor) -> torch.Tensor:
                logits_c = lm_head(h_chunk)
                return torch.nn.functional.cross_entropy(logits_c.float(), l_chunk, reduction="sum")

            for i in range(0, valid_hidden.size(0), 128):
                h_c = valid_hidden[i : i + 128]
                l_c = valid_labels[i : i + 128]
                if torch.is_grad_enabled() and h_c.requires_grad:
                    chunk_loss = torch.utils.checkpoint.checkpoint(_chunk_ce, h_c, l_c, use_reentrant=False)
                else:
                    chunk_loss = _chunk_ce(h_c, l_c)
                total_loss = total_loss + chunk_loss

            loss = total_loss / valid_labels.numel()
        else:
            loss = (lm_head(shift_hidden[:1]).float().sum()) * 0.0

        if torch.is_grad_enabled():
            RESUME_MANAGER.record_micro_loss(loss)

        return CausalLMOutputWithPast(loss=loss, logits=None)

    model.forward = types.MethodType(_chunked_loss_forward, model)
    model._active_ple_input_ids = None

    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    orig_resize = model.resize_token_embeddings

    def _fast_resize(new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=False, *r_args, **r_kwargs):
        res = orig_resize(
            new_num_tokens,
            pad_to_multiple_of=pad_to_multiple_of,
            mean_resizing=mean_resizing,
            *r_args,
            **r_kwargs,
        )
        for p in model.parameters():
            p.requires_grad = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return res

    model.resize_token_embeddings = _fast_resize

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        vram_gb = torch.cuda.memory_allocated() / (1024**3)
        print(f"[Qwen4Patch] Decoder ready in {time.monotonic() - t0:.1f}s | GPU VRAM allocated: {vram_gb:.2f} GB")
    return model


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    secs = int(round(seconds))
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    return f"{days}d {hours:02d}:{mins:02d}:{secs:02d}" if days > 0 else f"{hours:02d}:{mins:02d}:{secs:02d}"


def render_progress_bar(current: int, total: int, width: int = 12) -> str:
    if total <= 0:
        return f"[step {current}]"
    frac = min(1.0, max(0.0, current / total))
    filled = int(round(frac * width))
    return f"[{'#' * filled}{'-' * (width - filled)}] {frac * 100:5.1f}%"


def resolve_run_metadata_from_cli(argv=None) -> dict:
    args = list(sys.argv if argv is None else argv)
    meta = {"output_dir": None, "epochs": None, "batch_size": None, "gradient_accumulation_steps": None}
    config_path = None
    for i, arg in enumerate(args):
        if arg == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
        elif arg.startswith("--config="):
            config_path = arg.split("=", 1)[1]

    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            for line in f:
                clean = line.split("#", 1)[0].strip()
                for k in ("output_dir", "max_epochs", "epochs", "batch_size", "gradient_accumulation_steps"):
                    if clean.startswith(f"{k}:"):
                        val = clean.split(":", 1)[1].strip().strip('"').strip("'")
                        dest_k = "epochs" if k in ("epochs", "max_epochs") else k
                        meta[dest_k] = val if dest_k == "output_dir" else int(float(val))

    for i, arg in enumerate(args):
        for k in ("output_dir", "max_epochs", "epochs", "batch_size", "gradient_accumulation_steps"):
            dest_k = "epochs" if k in ("epochs", "max_epochs") else k
            if arg == f"--{k}" and i + 1 < len(args):
                val = args[i + 1]
                meta[dest_k] = val if dest_k == "output_dir" else int(float(val))
            elif arg.startswith(f"--{k}="):
                val = arg.split("=", 1)[1]
                meta[dest_k] = val if dest_k == "output_dir" else int(float(val))
    return meta


def resolve_output_dir_from_cli(argv=None) -> str | None:
    return resolve_run_metadata_from_cli(argv).get("output_dir")


class CheckpointResumeManager:
    def __init__(
        self,
        output_dir: str | None = None,
        save_every_steps: int | None = None,
        save_every_minutes: float | None = None,
        log_every_steps: int | None = None,
        log_every_micro_steps: int | None = None,
    ):
        self.reset(output_dir, save_every_steps, save_every_minutes, log_every_steps, log_every_micro_steps)

    def reset(
        self,
        output_dir: str | None = None,
        save_every_steps: int | None = None,
        save_every_minutes: float | None = None,
        log_every_steps: int | None = None,
        log_every_micro_steps: int | None = None,
    ) -> None:
        cli_meta = resolve_run_metadata_from_cli()
        self.output_dir = (
            output_dir
            or os.environ.get("MEMORILLA_OUTPUT_DIR")
            or os.environ.get("MEMORILLA_STAGE_DIR")
            or cli_meta.get("output_dir")
        )
        self.total_epochs = int(cli_meta.get("epochs") or os.environ.get("MEMORILLA_TOTAL_EPOCHS", "0") or 0)
        self.grad_accum = int(cli_meta.get("gradient_accumulation_steps") or 1)
        self.save_every_steps = int(
            save_every_steps if save_every_steps is not None else os.environ.get("MEMORILLA_SAVE_EVERY_STEPS", "50")
        )
        self.save_every_seconds = float(
            (save_every_minutes if save_every_minutes is not None else float(os.environ.get("MEMORILLA_SAVE_EVERY_MINUTES", "15")))
            * 60.0
        )
        self.log_every_steps = int(
            log_every_steps if log_every_steps is not None else os.environ.get("MEMORILLA_LOG_EVERY_STEPS", "1")
        )
        self.log_every_micro_steps = int(
            log_every_micro_steps if log_every_micro_steps is not None else os.environ.get("MEMORILLA_LOG_EVERY_MICRO_STEPS", "8")
        )
        self.model: nn.Module | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler = None
        self._trainer = None
        self._needs_lightning_ckpt_sync: bool = False

        self.current_epoch: int = 0
        self._epoch_cursor: int = 0
        self.global_step: int = 0
        self.current_micro_step: int = 0
        self.committed_micro_step: int = 0
        self.total_micro_steps_in_epoch: int = 0

        self.resume_epoch: int = 0
        self.resume_micro_step: int = 0
        self.pending_state: dict | None = None
        self._model_restored_for_loop: bool = False
        self.run_start_time: float = time.monotonic()
        self.epoch_start_time: float = time.monotonic()
        self.last_step_time: float = time.monotonic()
        self.ema_step_duration_s: float | None = None
        self.last_grad_norm: float = 0.0
        self._step_loss_sum: float = 0.0
        self._step_loss_count: int = 0
        self.last_step_loss: float | None = None
        self.ema_step_loss: float | None = None
        self.last_save_time: float = time.monotonic()
        self._signals_installed: bool = False

        if self.output_dir:
            self._discover_existing_checkpoint()

    def _discover_existing_checkpoint(self) -> None:
        if not self.output_dir or not os.path.exists(self.output_dir):
            return
        completed_epochs = []
        for ep_dir in sorted(glob.glob(os.path.join(self.output_dir, "epoch-*"))):
            m = re.search(r"epoch-(\d+)$", os.path.basename(ep_dir))
            mem_pt = os.path.join(ep_dir, "memory.pt")
            if m and os.path.exists(mem_pt):
                completed_epochs.append((int(m.group(1)), mem_pt))

        state_pt = os.path.join(self.output_dir, "resume_latest", "trainer_state.pt")
        if os.path.exists(state_pt):
            try:
                state = torch.load(state_pt, map_location="cpu", weights_only=False)
                self.pending_state = state
                self.resume_epoch = int(state.get("epoch", 0))
                self.resume_micro_step = int(state.get("committed_micro_step", 0))
                self.current_epoch = self.resume_epoch
                self.global_step = int(state.get("global_step", 0))
                self.committed_micro_step = self.resume_micro_step
                if state.get("last_step_loss") is not None:
                    self.last_step_loss = float(state["last_step_loss"])
                if state.get("ema_step_loss") is not None:
                    self.ema_step_loss = float(state["ema_step_loss"])
                print(
                    f"[Qwen4Resume] Found resumable state in {state_pt}: "
                    f"epoch={self.resume_epoch}, global_step={self.global_step}, "
                    f"committed_micro_step={self.resume_micro_step}"
                )
                return
            except Exception as exc:
                print(f"[Qwen4Resume] Warning: Could not load {state_pt} ({exc}); checking epoch-* checkpoints.")

        if completed_epochs:
            last_ep, last_mem_pt = completed_epochs[-1]
            self.resume_epoch = last_ep + 1
            self.resume_micro_step = 0
            self.current_epoch = self.resume_epoch
            self.pending_state = {
                "epoch": self.resume_epoch,
                "global_step": 0,
                "committed_micro_step": 0,
                "memory_state_dict": torch.load(last_mem_pt, map_location="cpu", weights_only=True),
            }
            print(f"[Qwen4Resume] Found completed epoch-{last_ep:02d}/memory.pt; will resume at epoch {self.resume_epoch}.")

    def register_model(self, model: nn.Module, output_dir: str | None = None) -> None:
        if output_dir and output_dir != self.output_dir:
            self.reset(output_dir=output_dir, save_every_steps=self.save_every_steps, save_every_minutes=self.save_every_seconds / 60.0)
        self.model = model
        self._model_restored_for_loop = False
        if self.pending_state and "memory_state_dict" in self.pending_state:
            model.load_state_dict(dict(self.pending_state["memory_state_dict"]), strict=False)
            print(f"[Qwen4Resume] Restored MemoryModule weights for {self.output_dir}")
        self.install_signal_handlers()

    def register_optimizer(self, optimizer: torch.optim.Optimizer) -> torch.optim.Optimizer:
        if getattr(optimizer, "_qwen4_resume_hooked", False):
            return optimizer
        self.optimizer = optimizer
        if self.pending_state and self.pending_state.get("optimizer_state_dict") is not None:
            try:
                optimizer.load_state_dict(self.pending_state["optimizer_state_dict"])
                print("[Qwen4Resume] Restored AdamW optimizer state.")
            except Exception as exc:
                print(f"[Qwen4Resume] Warning: Could not restore optimizer state ({exc}).")

        orig_step = optimizer.step

        def _wrapped_step(opt_self, *args, **kwargs):
            opt_self._opt_called = True
            result = orig_step(*args, **kwargs)
            grad_norm = self._compute_grad_norm()
            if grad_norm > 0.0:
                self.last_grad_norm = grad_norm
            self.on_optimizer_step()
            return result

        _wrapped_step._with_counter = True
        optimizer.step = types.MethodType(_wrapped_step, optimizer)
        optimizer._qwen4_resume_hooked = True
        return optimizer

    def _compute_grad_norm(self) -> float:
        if self.model is None:
            return 0.0
        sq_sum = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                g_norm = p.grad.detach().float().norm(2).item()
                sq_sum += g_norm * g_norm
        return math.sqrt(sq_sum)

    def _compute_proj_std(self) -> float:
        if self.model is None:
            return 0.0
        for m in self.model.modules():
            if isinstance(m, nn.Linear) and tuple(m.weight.shape) in [(2048, 2560), (2560, 2048), (2048, 2048)]:
                return m.weight.detach().float().std().item()
        for p in self.model.parameters():
            return p.detach().float().std().item()
        return 0.0

    def _get_current_lr(self) -> float:
        if self.optimizer is not None and self.optimizer.param_groups:
            return float(self.optimizer.param_groups[0].get("lr", 0.0))
        return 0.0

    def record_micro_loss(self, loss: torch.Tensor) -> None:
        if not torch.is_grad_enabled():
            return
        val = float(loss.detach().float().item())
        if math.isfinite(val):
            self._step_loss_sum += val
            self._step_loss_count += 1

    def sync_from_trainer(self, trainer) -> None:
        self._trainer = trainer
        tr_epoch = getattr(trainer, "current_epoch", None)
        if isinstance(tr_epoch, int) and tr_epoch >= 0:
            self.current_epoch = tr_epoch
            if self._epoch_cursor < tr_epoch:
                self._epoch_cursor = tr_epoch
        tr_max_ep = getattr(trainer, "max_epochs", None)
        if isinstance(tr_max_ep, int) and tr_max_ep > 0:
            self.total_epochs = tr_max_ep
        tr_step = getattr(trainer, "global_step", None)
        if isinstance(tr_step, int) and tr_step > self.global_step:
            self.global_step = tr_step

    def log_step_metrics(self, step_dt: float) -> None:
        if self._trainer is not None:
            tr_epoch = getattr(self._trainer, "current_epoch", None)
            if isinstance(tr_epoch, int) and tr_epoch >= 0:
                self.current_epoch = tr_epoch
            tr_max_ep = getattr(self._trainer, "max_epochs", None)
            if isinstance(tr_max_ep, int) and tr_max_ep > 0:
                self.total_epochs = tr_max_ep
        now = time.monotonic()
        elapsed_s = now - self.run_start_time
        rate_steps_per_s = 1.0 / max(1e-6, self.ema_step_duration_s or step_dt)
        total_m = self.total_micro_steps_in_epoch
        cur_m = self.committed_micro_step
        ep_bar = render_progress_bar(cur_m, total_m, width=12)
        ep_label = f"Ep {self.current_epoch + 1:02d}/{self.total_epochs:02d}" if self.total_epochs > 0 else f"Ep {self.current_epoch + 1:02d}"

        if total_m > 0 and cur_m > 0:
            msteps_per_step = float(self.grad_accum) if self.grad_accum > 1 else max(1.0, cur_m / max(1, self.global_step))
            msteps_per_s = rate_steps_per_s * msteps_per_step
            eta_epoch_s = max(0, total_m - cur_m) / max(1e-6, msteps_per_s)
            eta_stage_s = eta_epoch_s + (max(0, self.total_epochs - (self.current_epoch + 1)) * total_m) / max(1e-6, msteps_per_s)
            mstep_str = f"mstep {cur_m}/{total_m}"
        else:
            eta_epoch_s = eta_stage_s = float("nan")
            mstep_str = f"mstep {cur_m}"

        lr = self._get_current_lr()
        proj_std = self._compute_proj_std()
        steps_to_save = self.save_every_steps - (self.global_step % self.save_every_steps) if self.save_every_steps > 0 else 0

        if torch.cuda.is_available():
            vram_alloc_gb = torch.cuda.memory_allocated() / (1024**3)
            vram_peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            vram_resv_gb = torch.cuda.memory_reserved() / (1024**3)
            mem_str = f"VRAM: {vram_alloc_gb:.1f}/{vram_peak_gb:.1f}GB (Resv: {vram_resv_gb:.1f}GB)"
        else:
            vram_alloc_gb = vram_peak_gb = 0.0
            mem_str = "Dev: CPU"

        loss_str = (
            f"Loss: {self.last_step_loss:.4f} (EMA: {self.ema_step_loss:.4f}) | "
            if self.last_step_loss is not None and self.ema_step_loss is not None
            else ""
        )

        print(
            f"[Qwen4Metrics] {ep_label} {ep_bar} | Step {self.global_step} ({mstep_str}) | "
            f"{loss_str}LR: {lr:.2e} | GradNorm: {self.last_grad_norm:.4f} | ProjStd: {proj_std:.5f} | "
            f"{step_dt:.2f}s/step | Elapsed: {format_duration(elapsed_s)} | "
            f"EpETA: {format_duration(eta_epoch_s)} | StageETA: {format_duration(eta_stage_s)} | "
            f"{mem_str} | SaveIn: {steps_to_save}st"
        )

        if self.output_dir:
            try:
                os.makedirs(self.output_dir, exist_ok=True)
                record = {
                    "timestamp": time.time(),
                    "epoch": self.current_epoch,
                    "global_step": self.global_step,
                    "micro_step": cur_m,
                    "total_micro_steps": total_m,
                    "step_loss": round(self.last_step_loss, 6) if self.last_step_loss is not None else None,
                    "ema_loss": round(self.ema_step_loss, 6) if self.ema_step_loss is not None else None,
                    "lr": lr,
                    "grad_norm": round(self.last_grad_norm, 6),
                    "proj_weight_std": round(proj_std, 6),
                    "step_time_s": round(step_dt, 4),
                    "elapsed_s": round(elapsed_s, 2),
                    "vram_alloc_gb": round(vram_alloc_gb, 3),
                    "vram_peak_gb": round(vram_peak_gb, 3),
                }
                with open(os.path.join(self.output_dir, "metrics_history.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            except OSError:
                pass

    def register_scheduler(self, scheduler):
        self.scheduler = scheduler
        if self.pending_state and self.pending_state.get("scheduler_state_dict") is not None:
            try:
                import copy
                scheduler.load_state_dict(copy.deepcopy(self.pending_state["scheduler_state_dict"]))
                print("[Qwen4Resume] Restored LRScheduler state.")
            except Exception as exc:
                print(f"[Qwen4Resume] Warning: Could not restore scheduler state ({exc}).")
        return scheduler

    def _ensure_model_restored_before_loop(self) -> None:
        if not self._model_restored_for_loop and self.model is not None and self.pending_state is not None:
            if "memory_state_dict" in self.pending_state:
                self.model.load_state_dict(dict(self.pending_state["memory_state_dict"]), strict=False)
            if self.pending_state.get("torch_rng_state") is not None:
                try:
                    torch.set_rng_state(self.pending_state["torch_rng_state"])
                except Exception:
                    pass
            self._model_restored_for_loop = True

    def on_optimizer_step(self) -> None:
        now = time.monotonic()
        step_dt = max(1e-6, now - self.last_step_time)
        self.last_step_time = now
        self.ema_step_duration_s = step_dt if self.ema_step_duration_s is None else (0.2 * step_dt + 0.8 * self.ema_step_duration_s)
        self.global_step += 1
        self.committed_micro_step = self.current_micro_step

        if self._step_loss_count > 0:
            self.last_step_loss = self._step_loss_sum / self._step_loss_count
            self.ema_step_loss = self.last_step_loss if self.ema_step_loss is None else (0.1 * self.last_step_loss + 0.9 * self.ema_step_loss)
            self._step_loss_sum = 0.0
            self._step_loss_count = 0

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if self.log_every_steps > 0 and (self.global_step % self.log_every_steps == 0):
            self.log_step_metrics(step_dt)

        step_trigger = self.save_every_steps > 0 and (self.global_step % self.save_every_steps == 0)
        time_trigger = self.save_every_seconds > 0 and ((now - self.last_save_time) >= self.save_every_seconds)
        if step_trigger or time_trigger:
            self.save_checkpoint(reason=f"step_{self.global_step}")
            self._needs_lightning_ckpt_sync = True

    def save_checkpoint(self, reason: str = "manual") -> str | None:
        if self.model is None or not self.output_dir:
            return None
        resume_dir = os.path.join(self.output_dir, "resume_latest")
        os.makedirs(resume_dir, exist_ok=True)
        mem_sd = self.model.state_dict()
        state_payload = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "committed_micro_step": self.committed_micro_step,
            "last_step_loss": self.last_step_loss,
            "ema_step_loss": self.ema_step_loss,
            "memory_state_dict": mem_sd,
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer is not None else None,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "torch_rng_state": torch.get_rng_state(),
            "reason": reason,
            "timestamp": time.time(),
        }
        for path, payload in (
            (os.path.join(resume_dir, "trainer_state.pt"), state_payload),
            (os.path.join(resume_dir, "memory.pt"), mem_sd),
            (os.path.join(self.output_dir, "memory.pt"), mem_sd),
        ):
            tmp = path + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, path)

        if hasattr(self.model, "config"):
            try:
                cfg_dict = dataclasses.asdict(self.model.config)
                for cfg_dir in (self.output_dir, resume_dir):
                    with open(os.path.join(cfg_dir, "config.json"), "w", encoding="utf-8") as f:
                        json.dump(cfg_dict, f, indent=2)
                        f.write("\n")
            except Exception:
                pass

        self.last_save_time = time.monotonic()
        print(
            f"[Qwen4Resume] Saved atomic checkpoint ({reason}) -> {resume_dir} "
            f"[epoch={self.current_epoch}, global_step={self.global_step}, committed_micro_step={self.committed_micro_step}]"
        )
        return os.path.join(resume_dir, "trainer_state.pt")

    def iterate_dataloader(self, raw_iterable):
        if self._trainer is not None:
            self.sync_from_trainer(self._trainer)
            epoch_idx = self.current_epoch
        else:
            if self._epoch_cursor < self.resume_epoch:
                self._epoch_cursor = self.resume_epoch
            epoch_idx = self._epoch_cursor

        self._ensure_model_restored_before_loop()
        self.current_epoch = epoch_idx
        self.epoch_start_time = time.monotonic()
        self.last_step_time = time.monotonic()

        # Consume resume_micro_step once so subsequent epochs never re-skip even if Lightning closes the generator at N/N
        start_micro = self.resume_micro_step if (self._trainer is not None or epoch_idx == self.resume_epoch) else 0
        self.resume_micro_step = 0
        self.current_micro_step = start_micro
        self.committed_micro_step = start_micro

        source_obj = raw_iterable() if callable(raw_iterable) else raw_iterable
        try:
            self.total_micro_steps_in_epoch = len(source_obj)
        except TypeError:
            self.total_micro_steps_in_epoch = 0

        raw_iter = iter(source_obj)
        if start_micro > 0:
            print(f"[Qwen4Resume] Fast-forwarding epoch {epoch_idx} by {start_micro}/{self.total_micro_steps_in_epoch or '?'} micro-batches...")
            if hasattr(raw_iter, "_sampler_iter"):
                raw_iter._sampler_iter = itertools.islice(raw_iter._sampler_iter, start_micro, None)
            else:
                raw_iter = itertools.islice(raw_iter, start_micro, None)

        completed_naturally = False
        try:
            for batch in raw_iter:
                if self._trainer is not None:
                    tr_ep = getattr(self._trainer, "current_epoch", None)
                    if isinstance(tr_ep, int) and tr_ep >= 0:
                        self.current_epoch = tr_ep
                self.current_micro_step += 1
                is_commit_boundary = self.grad_accum > 1 and (
                    (self.current_micro_step - start_micro) % self.grad_accum == 0
                    or (self.total_micro_steps_in_epoch > 0 and self.current_micro_step == self.total_micro_steps_in_epoch)
                )
                if (
                    self.log_every_micro_steps > 0
                    and self.current_micro_step % self.log_every_micro_steps == 0
                    and not is_commit_boundary
                    and self.current_micro_step != self.committed_micro_step
                ):
                    ep_label = (
                        f"Ep {self.current_epoch + 1:02d}/{self.total_epochs:02d}"
                        if self.total_epochs > 0
                        else f"Ep {self.current_epoch + 1:02d}"
                    )
                    bar = render_progress_bar(self.current_micro_step, self.total_micro_steps_in_epoch, width=12)
                    run_loss_str = f" | RunLoss: {self._step_loss_sum / self._step_loss_count:.4f}" if self._step_loss_count > 0 else ""
                    print(
                        f"[Qwen4Heartbeat] {ep_label} {bar} | "
                        f"mstep {self.current_micro_step}/{self.total_micro_steps_in_epoch or '?'} "
                        f"(step={self.global_step}){run_loss_str} | Elapsed: {format_duration(time.monotonic() - self.run_start_time)}"
                    )
                yield batch
            completed_naturally = True
        finally:
            self._epoch_cursor = max(self._epoch_cursor, epoch_idx + 1)
            self.resume_micro_step = 0
            if completed_naturally and self._trainer is None:
                self.current_epoch = self._epoch_cursor
                self.current_micro_step = 0
                self.committed_micro_step = 0
                self.save_checkpoint(reason=f"epoch_{epoch_idx:02d}_complete")

    def install_signal_handlers(self) -> None:
        if self._signals_installed:
            return
        try:
            def _handle_signal(signum, frame):
                print(f"\n[Qwen4Resume] Caught signal {signum}! Saving atomic checkpoint before exiting...")
                self.save_checkpoint(reason=f"signal_{signum}")
                raise KeyboardInterrupt("Training paused cleanly via signal; checkpoint saved.")

            signal.signal(signal.SIGINT, _handle_signal)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _handle_signal)
            self._signals_installed = True
        except ValueError:
            pass


RESUME_MANAGER = CheckpointResumeManager()


def configure_qwen4_memory_module(
    memory_module: nn.Module,
    freeze_perceiver: bool = False,
    output_dir: str | None = None,
) -> nn.Module:
    if freeze_perceiver:
        proj_layer = None
        for _, module in memory_module.named_modules():
            if isinstance(module, nn.Linear) and tuple(module.weight.shape) in [(2048, 2560), (2560, 2048)]:
                proj_layer = module
                break
        for param in memory_module.parameters():
            param.requires_grad = False
        if proj_layer is not None:
            for param in proj_layer.parameters():
                param.requires_grad = True
        print("[Qwen4Patch] Stage 1 Mode: Perceiver frozen; only 2560 -> 2048 projector is trainable.")

    if output_dir or resolve_output_dir_from_cli() or os.environ.get("MEMORILLA_OUTPUT_DIR") or os.environ.get("MEMORILLA_STAGE_DIR"):
        RESUME_MANAGER.register_model(memory_module, output_dir=output_dir)
    return memory_module


def _patch_qwen4_tokenizer_instance(tok):
    if getattr(tok, "_qwen4_tok_patched", False):
        return tok
    cls = type(tok)
    if not getattr(cls, "_qwen4_len_patched", False):
        orig_len = cls.__len__

        def _safe_len(self):
            base = orig_len(self)
            added = getattr(self, "added_tokens_encoder", None) or {}
            if added:
                return max(base, max(added.values()) + 1)
            return base

        cls.__len__ = _safe_len
        cls._qwen4_len_patched = True

    if not getattr(cls, "_qwen4_tpl_patched", False):
        orig_tpl = cls.apply_chat_template

        def _qwen4_apply_chat_template(self, conversation, *args, **kwargs):
            if "enable_thinking" not in kwargs and "reasoning_effort" not in kwargs:
                kwargs["enable_thinking"] = False
            return orig_tpl(self, conversation, *args, **kwargs)

        cls.apply_chat_template = _qwen4_apply_chat_template
        cls._qwen4_tpl_patched = True

    tok._qwen4_tok_patched = True
    return tok


def install_runtime_monkeypatch() -> None:
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.preferred_blas_library('cublas')
        except Exception:
            pass
        vram_frac = float(os.environ.get("MEMORILLA_VRAM_FRACTION", "0.65"))
        try:
            torch.cuda.set_per_process_memory_fraction(vram_frac)
        except Exception:
            pass

    RESUME_MANAGER.reset()

    if not getattr(AutoConfig, "_qwen4_patched", False):
        orig_cfg = AutoConfig.from_pretrained

        @classmethod
        def _patched_cfg(cls, pretrained_model_name_or_path, *args, **kwargs):
            if _is_qwen4_name(pretrained_model_name_or_path):
                rev = _resolve_revision(pretrained_model_name_or_path, kwargs)
                if rev is not None:
                    kwargs.setdefault("revision", rev)
            res = orig_cfg.__func__(cls, pretrained_model_name_or_path, *args, **kwargs)
            cfg = res[0] if isinstance(res, tuple) else res
            if _is_qwen4_name(pretrained_model_name_or_path):
                _alias_qwen4_text_config_attrs(cfg)
            return res

        AutoConfig.from_pretrained = _patched_cfg
        AutoConfig._qwen4_patched = True

    if not getattr(AutoTokenizer, "_qwen4_patched", False):
        orig_tok = AutoTokenizer.from_pretrained

        @classmethod
        def _patched_tok(cls, pretrained_model_name_or_path, *args, **kwargs):
            if _is_qwen4_name(pretrained_model_name_or_path):
                rev = _resolve_revision(pretrained_model_name_or_path, kwargs)
                if rev is not None:
                    kwargs.setdefault("revision", rev)
                kwargs["trust_remote_code"] = True
                tok = orig_tok.__func__(cls, pretrained_model_name_or_path, *args, **kwargs)
                return _patch_qwen4_tokenizer_instance(tok)
            return orig_tok.__func__(cls, pretrained_model_name_or_path, *args, **kwargs)

        AutoTokenizer.from_pretrained = _patched_tok
        AutoTokenizer._qwen4_patched = True

    if not getattr(AutoModelForCausalLM, "_qwen4_patched", False):
        orig_lm = AutoModelForCausalLM.from_pretrained

        @classmethod
        def _patched_lm(cls, pretrained_model_name_or_path, *args, **kwargs):
            if _is_qwen4_name(pretrained_model_name_or_path):
                return load_qwen4_text_decoder(pretrained_model_name_or_path, *args, **kwargs)
            return orig_lm.__func__(cls, pretrained_model_name_or_path, *args, **kwargs)

        AutoModelForCausalLM.from_pretrained = _patched_lm
        AutoModelForCausalLM._qwen4_patched = True

    if not getattr(argparse._ActionsContainer, "_qwen4_patched", False):
        orig_add = argparse._ActionsContainer.add_argument

        def _patched_add(self, *args, **kwargs):
            if args == ("--init_memory",):
                args = ("--init_memory", "--pretrained_memory")
            return orig_add(self, *args, **kwargs)

        argparse._ActionsContainer.add_argument = _patched_add
        argparse._ActionsContainer._qwen4_patched = True

    if not getattr(torch.optim.AdamW, "_qwen4_patched", False):
        orig_adamw = torch.optim.AdamW.__init__

        def _patched_adamw(self, *args, **kwargs):
            orig_adamw(self, *args, **kwargs)
            if RESUME_MANAGER.model is not None and RESUME_MANAGER.output_dir:
                RESUME_MANAGER.register_optimizer(self)

        torch.optim.AdamW.__init__ = _patched_adamw
        torch.optim.AdamW._qwen4_patched = True

    if hasattr(torch.optim.lr_scheduler, "LRScheduler") and not getattr(torch.optim.lr_scheduler.LRScheduler, "_qwen4_patched", False):
        orig_sched = torch.optim.lr_scheduler.LRScheduler.__init__

        def _patched_sched(self, *args, **kwargs):
            orig_sched(self, *args, **kwargs)
            if RESUME_MANAGER.model is not None and RESUME_MANAGER.output_dir:
                RESUME_MANAGER.register_scheduler(self)

        torch.optim.lr_scheduler.LRScheduler.__init__ = _patched_sched
        torch.optim.lr_scheduler.LRScheduler._qwen4_patched = True

    if not getattr(torch.utils.data.DataLoader, "_qwen4_patched", False):
        orig_dl_init = torch.utils.data.DataLoader.__init__
        orig_dl_iter = torch.utils.data.DataLoader.__iter__

        def _patched_dl_init(self, *args, **kwargs):
            kwargs["pin_memory"] = False
            orig_dl_init(self, *args, **kwargs)

        def _patched_dl_iter(self):
            is_train = isinstance(getattr(self, "sampler", None), torch.utils.data.RandomSampler)
            if RESUME_MANAGER.model is not None and is_train and RESUME_MANAGER.output_dir:
                return RESUME_MANAGER.iterate_dataloader(lambda: orig_dl_iter(self))
            return orig_dl_iter(self)

        torch.utils.data.DataLoader.__init__ = _patched_dl_init
        torch.utils.data.DataLoader.__iter__ = _patched_dl_iter
        torch.utils.data.DataLoader._qwen4_patched = True

    try:
        import lightning.pytorch as pl

        if not getattr(pl.Trainer, "_qwen4_patched", False):
            orig_tr = pl.Trainer.__init__

            class _Qwen4LightningSyncCallback(pl.Callback):
                def on_train_start(self, trainer, pl_module):
                    RESUME_MANAGER.sync_from_trainer(trainer)
                    ckpt_step = int(getattr(trainer, "global_step", 0) or 0)
                    pending_step = int((RESUME_MANAGER.pending_state or {}).get("global_step", 0) or 0)

                    # Align mid-epoch fast-forward offset with Lightning's restored batch_progress when resuming last.ckpt
                    if getattr(trainer, "ckpt_path", None):
                        try:
                            pl_completed = int(trainer.fit_loop.epoch_loop.batch_progress.current.completed)
                        except Exception:
                            pl_completed = 0
                        RESUME_MANAGER.resume_epoch = RESUME_MANAGER.current_epoch
                        RESUME_MANAGER.resume_micro_step = pl_completed
                        RESUME_MANAGER.current_micro_step = pl_completed
                        RESUME_MANAGER.committed_micro_step = pl_completed

                    if (
                        RESUME_MANAGER.pending_state
                        and "memory_state_dict" in RESUME_MANAGER.pending_state
                        and pending_step >= ckpt_step
                    ):
                        pl_module.memory.load_state_dict(dict(RESUME_MANAGER.pending_state["memory_state_dict"]), strict=False)
                        print(
                            f"[Qwen4Resume] Confirmed resumed weights at "
                            f"epoch={RESUME_MANAGER.current_epoch}, step={RESUME_MANAGER.global_step}, "
                            f"mstep={RESUME_MANAGER.resume_micro_step}"
                        )

                def on_train_epoch_start(self, trainer, pl_module):
                    RESUME_MANAGER.sync_from_trainer(trainer)

                def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                    if (
                        RESUME_MANAGER._needs_lightning_ckpt_sync
                        and RESUME_MANAGER.global_step > 0
                        and RESUME_MANAGER.current_micro_step == RESUME_MANAGER.committed_micro_step
                        and RESUME_MANAGER.output_dir
                    ):
                        RESUME_MANAGER._needs_lightning_ckpt_sync = False
                        ckpt = os.path.join(RESUME_MANAGER.output_dir, "last.ckpt")
                        trainer.save_checkpoint(ckpt + ".tmp")
                        os.replace(ckpt + ".tmp", ckpt)

                def on_train_epoch_end(self, trainer, pl_module):
                    fin_ep = int(getattr(trainer, "current_epoch", RESUME_MANAGER.current_epoch) or 0)
                    RESUME_MANAGER.current_epoch = fin_ep + 1
                    RESUME_MANAGER._epoch_cursor = max(RESUME_MANAGER._epoch_cursor, fin_ep + 1)
                    RESUME_MANAGER.current_micro_step = 0
                    RESUME_MANAGER.committed_micro_step = 0
                    RESUME_MANAGER.resume_micro_step = 0
                    RESUME_MANAGER._needs_lightning_ckpt_sync = False
                    RESUME_MANAGER.save_checkpoint(reason=f"epoch_{fin_ep:02d}_complete")

                def on_exception(self, trainer, pl_module, exception):
                    if RESUME_MANAGER.output_dir and RESUME_MANAGER.global_step > 0 and RESUME_MANAGER.current_micro_step > 0:
                        ckpt = os.path.join(RESUME_MANAGER.output_dir, "last.ckpt")
                        try:
                            trainer.save_checkpoint(ckpt + ".tmp")
                            os.replace(ckpt + ".tmp", ckpt)
                            print(f"[Qwen4Resume] Saved Lightning last.ckpt on interrupt -> {ckpt}")
                        except Exception:
                            pass

            def _patched_tr(self, *args, **kwargs):
                cbs = list(kwargs.get("callbacks") or [])
                cbs.append(_Qwen4LightningSyncCallback())
                kwargs["callbacks"] = cbs
                orig_tr(self, *args, **kwargs)

            pl.Trainer.__init__ = _patched_tr
            pl.Trainer._qwen4_patched = True
    except ImportError:
        pass

    try:
        import memorilla
        import memorilla.embeddings
        import memorilla.llm
        import memorilla.utils

        if not getattr(memorilla.llm.MemoryLLM, "_qwen4_ple_patched", False):
            orig_mllm_fwd = memorilla.llm.MemoryLLM.forward

            def _ple_mllm_fwd(self, *args, **kwargs):
                input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
                if isinstance(input_ids, torch.Tensor) and hasattr(self.text_model, "_active_ple_input_ids"):
                    eos_id = getattr(self.tokenizer, "eos_token_id", None)
                    if isinstance(eos_id, list):
                        eos_id = eos_id[0]
                    if eos_id is None:
                        eos_id = 0
                    self.text_model._active_ple_input_ids = input_ids.masked_fill(
                        input_ids == self.memory_token_id, int(eos_id)
                    )
                try:
                    return orig_mllm_fwd(self, *args, **kwargs)
                finally:
                    if hasattr(self.text_model, "_active_ple_input_ids"):
                        self.text_model._active_ple_input_ids = None

            memorilla.llm.MemoryLLM.forward = _ple_mllm_fwd
            memorilla.llm.MemoryLLM._qwen4_ple_patched = True

        if hasattr(memorilla.utils, "read_recipe") and not getattr(memorilla.utils.read_recipe, "_qwen4_patched", False):
            orig_rr = memorilla.utils.read_recipe

            def _patched_rr(path):
                recipe = dict(orig_rr(path) or {})
                if "epochs" in recipe and "max_epochs" not in recipe:
                    recipe["max_epochs"] = recipe.pop("epochs")
                else:
                    recipe.pop("epochs", None)
                recipe.pop("bf16", None)
                recipe.pop("gradient_checkpointing", None)
                return recipe

            _patched_rr._qwen4_patched = True
            memorilla.utils.read_recipe = _patched_rr

        if hasattr(memorilla.embeddings, "EmbeddingStore") and not getattr(memorilla.embeddings.EmbeddingStore, "_qwen4_no_mmap", False):
            _ST_DTYPE_MAP = {
                "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32,
                "I64": torch.int64, "I32": torch.int32, "I16": torch.int16,
                "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool,
            }

            def _st_read_header(filepath):
                with open(filepath, "rb") as fp:
                    header_len = struct.unpack("<Q", fp.read(8))[0]
                    header = json.loads(fp.read(header_len).decode("utf-8"))
                base_offset = 8 + header_len
                meta = {}
                for k, v in header.items():
                    if k == "__metadata__":
                        continue
                    shape = list(v["shape"])
                    s_off, e_off = v["data_offsets"]
                    row_bytes = (e_off - s_off) // max(1, shape[0] if shape else 1)
                    meta[k] = (base_offset + s_off, _ST_DTYPE_MAP[v["dtype"]], shape, row_bytes)
                return meta

            def _st_read_slice(filepath, meta_tuple, start_row, num_rows):
                byte_offset, dtype, shape, row_bytes = meta_tuple
                out = torch.empty([num_rows] + shape[1:], dtype=dtype, device="cpu")
                nbytes = num_rows * row_bytes
                if nbytes > 0:
                    view = memoryview(out.view(torch.uint8).numpy()).cast("B")
                    with open(filepath, "rb") as fp:
                        fp.seek(byte_offset + start_row * row_bytes)
                        read_total = 0
                        while read_total < nbytes:
                            n = fp.readinto(view[read_total:])
                            if not n:
                                raise EOFError(f"Unexpected EOF reading {filepath} at row {start_row}")
                            read_total += n
                return out

            def _es_init(self, config, split, root=None, encoder=memorilla.embeddings.DEFAULT_ENCODER):
                self.config = config
                self.split = split
                self.directory = memorilla.embeddings.embedding_dir(
                    config, split, root if root is not None else memorilla.embeddings.data_root(), encoder
                )
                missing = memorilla.embeddings.missing_files(self.directory)
                if missing:
                    raise FileNotFoundError(f"Embeddings of {config}/{split} in {self.directory} lack {missing}.")
                idx_path = self.directory / memorilla.embeddings.INDEX_FILE
                idx_meta = _st_read_header(idx_path)
                self.collection_ids = _st_read_slice(idx_path, idx_meta["collection_ids"], 0, idx_meta["collection_ids"][2][0])
                self._shard = _st_read_slice(idx_path, idx_meta["shard"], 0, idx_meta["shard"][2][0])
                self._start = _st_read_slice(idx_path, idx_meta["start"], 0, idx_meta["start"][2][0])
                self._length = _st_read_slice(idx_path, idx_meta["length"], 0, idx_meta["length"][2][0])
                self._handles = {}

            def _es_open(self, filename):
                if filename not in self._handles:
                    self._handles[filename] = _st_read_header(self.directory / filename)
                return self._handles[filename]

            memorilla.embeddings.EmbeddingStore.__init__ = _es_init
            memorilla.embeddings.EmbeddingStore._open = _es_open
            memorilla.embeddings.EmbeddingStore.num_questions = property(
                lambda self: int(self._open(memorilla.embeddings.QUESTIONS_FILE)[memorilla.embeddings.TENSOR_NAME][2][0])
            )
            memorilla.embeddings.EmbeddingStore.documents = lambda self, cid: (
                lambda pos: _st_read_slice(
                    self.directory / memorilla.embeddings.SHARD_TEMPLATE.format(int(self._shard[pos])),
                    self._open(memorilla.embeddings.SHARD_TEMPLATE.format(int(self._shard[pos])))[memorilla.embeddings.TENSOR_NAME],
                    int(self._start[pos]),
                    int(self._length[pos]),
                )
            )(self._position(cid))
            memorilla.embeddings.EmbeddingStore.question = lambda self, row: _st_read_slice(
                self.directory / memorilla.embeddings.QUESTIONS_FILE,
                self._open(memorilla.embeddings.QUESTIONS_FILE)[memorilla.embeddings.TENSOR_NAME],
                int(row),
                1,
            )[0]
            memorilla.embeddings.EmbeddingStore.questions = lambda self: _st_read_slice(
                self.directory / memorilla.embeddings.QUESTIONS_FILE,
                self._open(memorilla.embeddings.QUESTIONS_FILE)[memorilla.embeddings.TENSOR_NAME],
                0,
                int(self._open(memorilla.embeddings.QUESTIONS_FILE)[memorilla.embeddings.TENSOR_NAME][2][0]),
            )
            memorilla.embeddings.EmbeddingStore._qwen4_no_mmap = True

        if hasattr(memorilla, "MemoryConfig") and not getattr(memorilla.MemoryConfig, "_qwen4_patched", False):
            orig_mc = memorilla.MemoryConfig.__init__
            valid_fields = {f.name for f in dataclasses.fields(memorilla.MemoryConfig)}
            memorilla.MemoryConfig.__init__ = lambda self, *a, **kw: orig_mc(
                self, *a, **{k: v for k, v in kw.items() if k in valid_fields}
            )
            memorilla.MemoryConfig._qwen4_patched = True

        if hasattr(memorilla, "MemoryModule") and not getattr(memorilla.MemoryModule, "_qwen4_patched", False):
            orig_mm = memorilla.MemoryModule.__init__

            def _patched_mm(self, *args, **kwargs):
                freeze_flag = kwargs.pop("freeze_perceiver", os.environ.get("MEMORILLA_FREEZE_PERCEIVER", "0") == "1")
                orig_mm(self, *args, **kwargs)
                configure_qwen4_memory_module(self, freeze_perceiver=freeze_flag)

            memorilla.MemoryModule.__init__ = _patched_mm
            memorilla.MemoryModule._qwen4_patched = True

        from memorilla.memory import MemoryModule
        if not getattr(MemoryModule, "_fp32_master_patched", False):
            _orig_mem_to = MemoryModule.to

            def _fp32_master_to(self, *args, **kwargs):
                new_args = [torch.float32 if a in (torch.bfloat16, torch.float16) else a for a in args]
                if kwargs.get("dtype") in (torch.bfloat16, torch.float16):
                    kwargs["dtype"] = torch.float32
                return _orig_mem_to(self, *new_args, **kwargs)

            MemoryModule.to = _fp32_master_to
            MemoryModule.bfloat16 = lambda self: _orig_mem_to(self, dtype=torch.float32)
            MemoryModule.half = lambda self: _orig_mem_to(self, dtype=torch.float32)
            MemoryModule._fp32_master_patched = True
    except ImportError:
        pass


def patch_scripts(memorilla_root: str = ".") -> None:
    gemma_block = re.compile(
        r"^# \[GEMMA4_MEMORILLA_PATCH\]\r?\nimport apply_gemma4_patch\r?\napply_gemma4_patch\.install_runtime_monkeypatch\(\)\r?\n",
        flags=re.MULTILINE,
    )
    marker = "# [QWEN4_MEMORILLA_PATCH]"
    injection = f"{marker}\nimport apply_qwen4_patch\napply_qwen4_patch.install_runtime_monkeypatch()\n"
    for script_name in ("train.py", "evaluate.py"):
        script = os.path.join(memorilla_root, script_name)
        if not os.path.exists(script):
            continue
        with open(script, "r", encoding="utf-8") as f:
            src = f.read()
        src = gemma_block.sub("", src)
        if marker not in src:
            src = injection + src
        with open(script, "w", encoding="utf-8") as f:
            f.write(src)
        print(f"[Qwen4Patch] Activated Qwen4 runtime monkey-patch in {script}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--memorilla_root", type=str, default=".")
    cli_args, _ = parser.parse_known_args()
    patch_scripts(cli_args.memorilla_root)


