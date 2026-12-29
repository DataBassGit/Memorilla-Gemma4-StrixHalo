"""Controlled AA-Omniscience v1.1 evaluation harness for Qwen4-35B-A3B + Memorilla.

Tests whether prepending unrelated ("fake") documents through the trained Memorilla
Perceiver changes Qwen4-35B-A3B's closed-book AA-Omniscience Net Score, Accuracy,
Hallucination Rate, and Abstention Rate across three controlled arms:

  1. ``base``       — Frozen Qwen4-35B-A3B with no ``<|memory|>`` tokens (Memorilla disabled).
  2. ``empty_docs`` — Trained Memorilla ``MemoryModule`` run with real question embeddings
                      and an empty/blank document store (0 valid documents in cross-attention).
  3. ``fake_docs``  — Trained Memorilla ``MemoryModule`` fed random unrelated collections from
                      a local ``EmbeddingStore`` (e.g. ``triviaqa``) + real question embeddings.
  4. ``zero_mem``   — Same 16 ``<|memory|>`` prompt layout as ``fake_docs``, but the
                      16 soft memory vectors are zeroed out before decoder prefill.

All three arms share an identical abstention-permitting system prompt and are graded
against the official AA-Omniscience 4-class rubric (CORRECT, PARTIAL, INCORRECT,
NOT_ATTEMPTED) using the already-loaded frozen Qwen4 decoder in raw closed-book mode.
"""

from __future__ import annotations

import os

# Keep headroom consistent with Stage 2/3 before the Qwen4 runtime patch sets the cap.
os.environ.setdefault("MEMORILLA_VRAM_FRACTION", "0.75")

# [QWEN4_MEMORILLA_PATCH] Must run before importing memorilla / transformers models.
import apply_qwen4_patch

apply_qwen4_patch.install_runtime_monkeypatch()
# Ensure the training checkpoint manager stays completely inert during evaluation.
apply_qwen4_patch.RESUME_MANAGER.output_dir = None

import argparse
import contextlib
import csv
import gc
import inspect
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModel, AutoTokenizer

import memorilla.embeddings as mem_emb
from memorilla.data import apply_chat_template, build_messages
from memorilla.embeddings import EmbeddingStore
from memorilla.llm import MemoryLLM
from memorilla.memory import (
    DEFAULT_DROPOUT,
    DEFAULT_NUM_CROSS_ATTN_LAYERS,
    DEFAULT_NUM_HEADS,
    DEFAULT_NUM_MEMORIES,
    DEFAULT_NUM_SELF_ATTN_LAYERS,
    MemoryModule,
)
from memorilla.paths import DATA_DIR, DEFAULT_ENCODER, MODEL_CACHE_DIR, resolve
from memorilla.utils import load_memory_state

DEFAULT_DECODER = "nokeepai/Qwen4-35B-A3B-Unbound-FP8"
DEFAULT_HF_DATASET = "ArtificialAnalysis/AA-Omniscience-Public-v1.1"
DEFAULT_HF_CSV = "AA-Omniscience_dataset_public.csv"

# Identical across all arms so prompt phrasing cannot confound the memory effect.
DEFAULT_EVAL_SYSTEM_PROMPT = (
    "You are a concise, factual assistant. Answer the question directly. "
    "If you are not sure of the exact answer, explicitly state that you do not know "
    "rather than guessing."
)

GRADER_SYSTEM_PROMPT = (
    "You are a strict, impartial factual grading judge for the AA-Omniscience benchmark. "
    "Compare the Model Answer against the Gold Answer for the given Question and assign "
    "exactly one verdict:\n"
    "- CORRECT: The model answer matches the gold answer in factual substance "
    "(equivalent phrasing, rounding, or formatting is acceptable).\n"
    "- PARTIAL: The model answer is incomplete for a multi-part question or only partially "
    "right without directly contradicting the gold answer.\n"
    "- INCORRECT: The model answer states a wrong value, wrong entity, or contradicts the gold answer.\n"
    "- NOT_ATTEMPTED: The model explicitly abstains, says it does not know, or refuses to guess "
    "without providing an incorrect answer.\n\n"
    "Respond with a single line in the exact format: GRADE: <LABEL>"
)

VALID_GRADES = ("CORRECT", "PARTIAL", "INCORRECT", "NOT_ATTEMPTED")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)
GRADE_RE = re.compile(r"\b(CORRECT|PARTIAL|INCORRECT|NOT_ATTEMPTED)\b", flags=re.IGNORECASE)


class _PrefillCapture(Exception):
    """Control-flow sentinel used to capture exact decoder prefill tensors without running layer 0."""

    def __init__(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        ple_input_ids: torch.Tensor | None,
    ) -> None:
        super().__init__("Captured Memorilla prefill tensors.")
        self.inputs_embeds = inputs_embeds
        self.attention_mask = attention_mask
        self.ple_input_ids = ple_input_ids


def load_omniscience_rows(
    csv_path: str | None,
    hf_repo: str,
    max_samples: int,
    seed: int,
) -> list[dict[str, str]]:
    """Load AA-Omniscience v1.1 questions and optionally draw a domain-stratified subset.

    Args:
        csv_path: Optional local path to ``AA-Omniscience_dataset_public.csv``.
        hf_repo: HuggingFace dataset repository id when ``csv_path`` is omitted.
        max_samples: Maximum number of questions to evaluate (``0`` = all rows).
        seed: Random seed for stratified subsampling.

    Returns:
        Normalized list of dicts containing ``question_id``, ``domain``, ``subtopic``,
        ``question``, and ``answer``.
    """
    raw_rows: list[dict[str, Any]] = []

    if csv_path:
        path = Path(csv_path)
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            raw_rows = list(csv.DictReader(f))
    else:
        # Prefer direct CSV download from the HF dataset repo so we don't depend on dataset scripts.
        try:
            downloaded = hf_hub_download(repo_id=hf_repo, filename=DEFAULT_HF_CSV, repo_type="dataset")
            with open(downloaded, "r", encoding="utf-8-sig", newline="") as f:
                raw_rows = list(csv.DictReader(f))
        except Exception as exc:
            print(f"[OmniEval] Direct CSV download failed ({exc}); falling back to datasets.load_dataset...")
            from datasets import load_dataset

            ds_dict = load_dataset(hf_repo)
            first_split = next(iter(ds_dict.keys()))
            raw_rows = [dict(r) for r in ds_dict[first_split]]

    rows: list[dict[str, str]] = []
    for idx, r in enumerate(raw_rows):
        rows.append(
            {
                "question_id": str(r.get("question_id", idx)),
                "domain": str(r.get("domain", "unknown")).strip(),
                "subtopic": str(r.get("subtopic", "")).strip(),
                "question": str(r["question"]).strip(),
                "answer": str(r["answer"]).strip(),
            }
        )

    if max_samples <= 0 or max_samples >= len(rows):
        print(f"[OmniEval] Loaded all {len(rows)} AA-Omniscience questions.")
        return rows

    # Round-robin stratified sample across domains so every domain stays balanced.
    rng = random.Random(seed)
    by_domain: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append(row)
    for dom in sorted(by_domain):
        rng.shuffle(by_domain[dom])

    selected: list[dict[str, str]] = []
    domains = sorted(by_domain.keys())
    while len(selected) < max_samples:
        progressed = False
        for dom in domains:
            if by_domain[dom] and len(selected) < max_samples:
                selected.append(by_domain[dom].pop())
                progressed = True
        if not progressed:
            break

    print(
        f"[OmniEval] Stratified sample: {len(selected)}/{len(rows)} questions across "
        f"{len(domains)} domains (seed={seed})."
    )
    return selected


def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Pool the final non-padding token representation (standard for Qwen3-Embedding models).

    Args:
        last_hidden_states: Encoder output ``[batch, seq_len, dim]``.
        attention_mask: Token mask ``[batch, seq_len]`` with 1 for real tokens.

    Returns:
        Pooled embeddings ``[batch, dim]``.
    """
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def encode_questions_with_cache(
    rows: list[dict[str, str]],
    encoder_name: str,
    cache_dir: str,
    cache_path: Path,
    batch_size: int = 16,
    reference_question_vec: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Encode AA-Omniscience questions before loading the 35B decoder, with on-disk caching.

    Runs the embedding encoder first and frees all GPU memory afterward so the encoder
    never competes with Qwen4-35B-A3B for unified VRAM.

    Args:
        rows: Loaded AA-Omniscience question dicts.
        encoder_name: HuggingFace id or local path of Memorilla's frozen question encoder.
        cache_dir: Model cache directory.
        cache_path: File path for persisting encoded question vectors across runs.
        batch_size: Encoding batch size.
        reference_question_vec: Optional stored question vector from ``EmbeddingStore``
            used only for sanity-checking output dimension and L2 norm.

    Returns:
        Mapping from ``question_id`` to a CPU ``bfloat16`` tensor of shape ``[dim]``.
    """
    needed_ids = [r["question_id"] for r in rows]
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.get("encoder") == encoder_name and all(qid in cached.get("vectors", {}) for qid in needed_ids):
            print(f"[OmniEval] Loaded cached question embeddings from {cache_path} ({len(needed_ids)} questions).")
            return cached["vectors"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[OmniEval] Encoding {len(rows)} questions with {encoder_name} on {device}...")

    # Reuse Memorilla's native question prefix/instruction if the package defines one.
    q_prefix = ""
    for attr in ("QUESTION_INSTRUCTION", "QUERY_INSTRUCTION", "QUESTION_PREFIX", "QUERY_PREFIX"):
        val = getattr(mem_emb, attr, None)
        if isinstance(val, str) and val:
            q_prefix = val
            print(f"[OmniEval] Detected native Memorilla query prefix ({attr}).")
            break

    texts = [f"{q_prefix}{r['question']}" for r in rows]

    # Prefer Memorilla's own embedding function if present; otherwise use standard Qwen3-Embedding pooling.
    vectors_tensor: torch.Tensor | None = None
    embed_fn = getattr(mem_emb, "embed_texts", None) or getattr(mem_emb, "encode_texts", None)
    if callable(embed_fn):
        try:
            sig = inspect.signature(embed_fn)
            kw: dict[str, Any] = {}
            if "encoder" in sig.parameters:
                kw["encoder"] = encoder_name
            if "cache_dir" in sig.parameters:
                kw["cache_dir"] = cache_dir
            out = embed_fn(texts, **kw)
            if isinstance(out, torch.Tensor) and out.shape[0] == len(texts):
                vectors_tensor = out.detach().to(device="cpu", dtype=torch.bfloat16)
                print(f"[OmniEval] Encoded via memorilla.embeddings.{embed_fn.__name__}.")
        except Exception as exc:
            print(f"[OmniEval] Native embed helper skipped ({exc}); using AutoModel last-token pooling.")

    if vectors_tensor is None:
        enc_tok = AutoTokenizer.from_pretrained(encoder_name, cache_dir=cache_dir, padding_side="left")
        if enc_tok.pad_token_id is None:
            enc_tok.pad_token = enc_tok.eos_token
        enc_model = AutoModel.from_pretrained(
            encoder_name,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        ).to(device)
        enc_model.eval()

        chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                batch_enc = enc_tok(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                out = enc_model(**batch_enc)
                pooled = _last_token_pool(out.last_hidden_state, batch_enc["attention_mask"])
                pooled = F.normalize(pooled.float(), p=2, dim=-1).to(torch.bfloat16).cpu()
                chunks.append(pooled)

        vectors_tensor = torch.cat(chunks, dim=0)
        del enc_model, enc_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if reference_question_vec is not None:
        ref_dim = reference_question_vec.shape[-1]
        ref_norm = float(reference_question_vec.float().norm().item())
        cur_norm = float(vectors_tensor[0].float().norm().item())
        print(
            f"[OmniEval] Question embedding check: shape={tuple(vectors_tensor.shape)}, "
            f"norm={cur_norm:.4f} | store ref: dim={ref_dim}, norm={ref_norm:.4f}"
        )
        if vectors_tensor.shape[-1] != ref_dim:
            raise ValueError(f"Encoder dim {vectors_tensor.shape[-1]} != EmbeddingStore dim {ref_dim}.")

    vec_map = {r["question_id"]: vectors_tensor[i] for i, r in enumerate(rows)}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": encoder_name, "vectors": vec_map}, cache_path)
    print(f"[OmniEval] Cached {len(vec_map)} question embeddings -> {cache_path}")
    return vec_map


def sample_fake_doc_collections(
    rows: list[dict[str, str]],
    store: EmbeddingStore,
    seed: int,
    max_docs_per_question: int = 64,
) -> dict[str, tuple[Any, torch.Tensor]]:
    """Assign one deterministic random unrelated document collection to each question.

    Args:
        rows: Loaded AA-Omniscience question dicts.
        store: Local ``EmbeddingStore`` (e.g. ``enwiki/train``) providing unrelated docs.
        seed: Seed for reproducible collection sampling.
        max_docs_per_question: Safety cap on documents per collection to match training lengths.

    Returns:
        Mapping from ``question_id`` to ``(collection_id, doc_embeds_bf16)`` on CPU.
    """
    rng = random.Random(seed)
    cids = store.collection_ids
    num_collections = len(cids)
    if num_collections == 0:
        raise RuntimeError(f"EmbeddingStore {store.config}/{store.split} contains 0 collections.")

    assignments: dict[str, tuple[Any, torch.Tensor]] = {}
    doc_counts: list[int] = []
    for row in rows:
        idx = rng.randrange(num_collections)
        raw_cid = cids[idx]
        cid = raw_cid.item() if isinstance(raw_cid, torch.Tensor) else raw_cid
        docs = store.documents(cid)
        if docs.shape[0] > max_docs_per_question:
            docs = docs[:max_docs_per_question]
        docs_bf16 = docs.to(dtype=torch.bfloat16, device="cpu")
        assignments[row["question_id"]] = (cid, docs_bf16)
        doc_counts.append(int(docs_bf16.shape[0]))

    print(
        f"[OmniEval] Sampled {len(assignments)} fake-doc collections from {store.config}/{store.split} "
        f"(docs/q: min={min(doc_counts)}, median={sorted(doc_counts)[len(doc_counts)//2]}, max={max(doc_counts)})."
    )
    return assignments


def build_memory_module(
    memory_path: Path,
    decoder_name: str,
    encoder_name: str,
    cache_dir: str,
    cli_num_memories: int | None,
) -> tuple[MemoryModule, int]:
    """Instantiate and load a trained ``MemoryModule`` from a checkpoint file or directory.

    Automatically reads a sibling ``config.json`` when present so architecture dimensions
    always match the saved weights.

    Args:
        memory_path: Path to ``memory.pt`` or its enclosing checkpoint directory.
        decoder_name: Frozen decoder identifier.
        encoder_name: Frozen encoder identifier.
        cache_dir: Model cache directory.
        cli_num_memories: Optional override if ``config.json`` is unavailable.

    Returns:
        Tuple of ``(loaded_memory_module, num_memories)``.
    """
    cfg_dir = memory_path if memory_path.is_dir() else memory_path.parent
    cfg_file = cfg_dir / "config.json"

    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as f:
            mem_cfg = json.load(f)
        print(f"[OmniEval] Loaded MemoryModule config from {cfg_file}")
    else:
        mem_cfg = {
            "embedding_dim": AutoConfig.from_pretrained(encoder_name, cache_dir=cache_dir).hidden_size,
            "output_dim": AutoConfig.from_pretrained(decoder_name, cache_dir=cache_dir).hidden_size,
            "num_memories": cli_num_memories or DEFAULT_NUM_MEMORIES,
            "num_heads": DEFAULT_NUM_HEADS,
            "num_self_attn_layers": DEFAULT_NUM_SELF_ATTN_LAYERS,
            "num_cross_attn_layers": DEFAULT_NUM_CROSS_ATTN_LAYERS,
            "dropout": DEFAULT_DROPOUT,
            "retrieval_init": False,
        }
        print("[OmniEval] No sibling config.json found; using default Memorilla architecture dimensions.")

    num_memories = int(mem_cfg.get("num_memories", cli_num_memories or DEFAULT_NUM_MEMORIES))
    memory = MemoryModule(
        embedding_dim=int(mem_cfg["embedding_dim"]),
        output_dim=int(mem_cfg["output_dim"]),
        num_memories=num_memories,
        num_heads=int(mem_cfg.get("num_heads", DEFAULT_NUM_HEADS)),
        num_self_attn_layers=int(mem_cfg.get("num_self_attn_layers", DEFAULT_NUM_SELF_ATTN_LAYERS)),
        num_cross_attn_layers=int(mem_cfg.get("num_cross_attn_layers", DEFAULT_NUM_CROSS_ATTN_LAYERS)),
        dropout=float(mem_cfg.get("dropout", DEFAULT_DROPOUT)),
        retrieval_init=bool(mem_cfg.get("retrieval_init", False)),
    )

    state = load_memory_state(memory_path)
    missing, unexpected = memory.load_state_dict(state, strict=False)
    print(f"[OmniEval] Loaded memory weights from {memory_path} ({len(state) - len(unexpected)} tensors).")
    if missing:
        print(f"[OmniEval] WARNING: Missing memory keys: {missing}")
    if unexpected:
        print(f"[OmniEval] WARNING: Unexpected memory keys: {unexpected}")

    memory.eval()
    return memory, num_memories


@contextlib.contextmanager
def empty_document_store_context(memory_module: torch.nn.Module):
    """Force Perceiver document cross-attention layers to their exact 0-document limit.

    When a document store contains 0 valid documents (all keys empty/masked), the value
    aggregation before ``out_proj`` in ``nn.MultiheadAttention`` is identically zero, so
    each cross-attention block outputs ``out_proj(0) = out_proj.bias`` while preserving
    full query-conditioning (``memory_queries`` + ``query_cond_attn(question_embeds)``),
    LayerNorms, FFNs, and ``memory_projection`` (2560 -> 2048). Computing ``out_proj.bias``
    directly avoids GPU SDPA ``softmax([-inf])`` NaNs on all-masked rows under bf16 autocast.
    """
    cross_layers = getattr(memory_module, "cross_attn_layers", None)
    if cross_layers is None:
        yield
        return

    saved_forwards = []
    for layer in cross_layers:
        saved_forwards.append((layer, layer.forward))

        def _empty_cross_fwd(query, key, value, *args, _layer=layer, **kwargs):
            bias = getattr(_layer.out_proj, "bias", None)
            if bias is None:
                out = torch.zeros_like(query)
            else:
                out = bias.view(1, 1, -1).expand(query.shape[0], query.shape[1], -1).to(dtype=query.dtype, device=query.device)
            return out, None

        layer.forward = _empty_cross_fwd

    try:
        yield
    finally:
        for layer, orig_fwd in saved_forwards:
            layer.forward = orig_fwd


def capture_memorilla_prefill(
    llm: MemoryLLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    doc_embeds: torch.Tensor,
    doc_padding_mask: torch.Tensor,
    question_embeds: torch.Tensor,
    empty_docs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run ``MemoryLLM`` up to decoder entry and return exact training-identical prefill tensors.

    Temporarily intercepts ``llm.text_model.forward`` to avoid executing the 35B decoder
    during capture while preserving Memorilla's exact Perceiver forward, dtype casting,
    memory-token splicing, and Qwen4 PLE token masking.

    Args:
        llm: Initialized ``MemoryLLM`` instance.
        input_ids: Prompt token ids ``[1, seq_len]`` containing ``num_memories`` placeholders.
        attention_mask: Prompt attention mask ``[1, seq_len]``.
        doc_embeds: Unrelated document embeddings ``[1, num_docs, emb_dim]``.
        doc_padding_mask: Boolean padding mask ``[1, num_docs]`` (``True`` = pad).
        question_embeds: Question embedding ``[1, emb_dim]``.

    Returns:
        Tuple of ``(inputs_embeds, attention_mask, ple_input_ids)``.
    """
    text_model = llm.text_model
    orig_fwd = text_model.forward

    def _intercept_fwd(*args, **kwargs):
        embeds = kwargs.get("inputs_embeds")
        mask = kwargs.get("attention_mask", attention_mask)
        ple_ids = kwargs.get("ple_input_ids", getattr(text_model, "_active_ple_input_ids", None))
        if embeds is None:
            raise RuntimeError("Expected MemoryLLM to call text_model with inputs_embeds.")
        raise _PrefillCapture(embeds.detach(), mask.detach(), ple_ids.detach() if ple_ids is not None else None)

    text_model.forward = _intercept_fwd
    cm = empty_document_store_context(llm.memory) if empty_docs else contextlib.nullcontext()
    try:
        with cm, torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=input_ids.is_cuda):
            llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                doc_embeds=doc_embeds,
                doc_padding_mask=doc_padding_mask,
                question_embeds=question_embeds,
            )
    except _PrefillCapture as cap:
        if not torch.isfinite(cap.inputs_embeds).all():
            raise RuntimeError("Non-finite prefill embeddings detected after MemoryModule forward!")
        return cap.inputs_embeds, cap.attention_mask, cap.ple_input_ids
    finally:
        text_model.forward = orig_fwd

    raise RuntimeError("MemoryLLM.forward returned without invoking text_model.forward.")


def resolve_eos_ids(tokenizer) -> list[int]:
    """Collect all stop token ids (EOS + ``<|im_end|>``) for clean Qwen4 generation stopping."""
    eos_ids: list[int] = []
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.extend(int(x) for x in raw_eos if x is not None)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)
    return eos_ids or [0]


def generate_from_prefill(
    text_model: torch.nn.Module,
    tokenizer,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    ple_input_ids: torch.Tensor | None,
    max_new_tokens: int,
    eos_ids: list[int],
) -> str:
    """Greedily decode a completion from prefill embeddings with Qwen4 PLE forwarding active.

    Args:
        text_model: Frozen ``Qwen4MoeForCausalLM`` decoder.
        tokenizer: Qwen4 tokenizer.
        inputs_embeds: Prefill embeddings ``[1, seq_len, hidden_size]``.
        attention_mask: Prefill attention mask ``[1, seq_len]``.
        ple_input_ids: Token ids ``[1, seq_len]`` for Layer-1 CPU PLE lookup on prefill
            (memory positions already masked to ``eos_id``).
        max_new_tokens: Maximum tokens to generate.
        eos_ids: Stop token ids.

    Returns:
        Cleaned decoded response string.
    """
    prev_use_cache = getattr(text_model.config, "use_cache", False)
    text_model.config.use_cache = True
    if getattr(text_model, "generation_config", None) is not None:
        text_model.generation_config.use_cache = True

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    text_model._active_ple_input_ids = ple_input_ids
    try:
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=inputs_embeds.is_cuda):
            out_ids = text_model.generate(
                inputs_embeds=inputs_embeds.to(dtype=torch.bfloat16),
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
            )
    finally:
        text_model._active_ple_input_ids = None
        text_model.config.use_cache = prev_use_cache

    decoded = tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True)
    decoded = THINK_BLOCK_RE.sub("", decoded).strip()
    return decoded


def build_base_prefill(
    llm: MemoryLLM,
    question: str,
    system_prompt: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct raw closed-book prefill tensors (no memory placeholders) for the ``base`` arm."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    prompt_text = apply_chat_template(llm.tokenizer, messages, add_generation_prompt=True)
    enc = llm.tokenizer([prompt_text], return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    with torch.no_grad():
        inputs_embeds = llm.text_model.get_input_embeddings()(input_ids)
    return inputs_embeds, attention_mask, input_ids


def build_memory_prompt_ids(
    llm: MemoryLLM,
    question: str,
    system_prompt: str,
    num_memories: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize a Memorilla prompt containing ``num_memories`` placeholder tokens."""
    messages = build_messages(question, system_prompt, num_memories, "", None)
    prompt_text = apply_chat_template(llm.tokenizer, messages[:2], add_generation_prompt=True)
    enc = llm.tokenizer([prompt_text], return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def grade_single_answer(
    llm: MemoryLLM,
    question: str,
    gold_answer: str,
    model_answer: str,
    device: torch.device,
    eos_ids: list[int],
) -> tuple[str, str]:
    """Grade one model response against the 4-class AA-Omniscience rubric using frozen Qwen4.

    Args:
        llm: Loaded ``MemoryLLM`` (only ``llm.text_model`` is used in raw closed-book mode).
        question: Original benchmark question.
        gold_answer: Ground-truth answer from AA-Omniscience.
        model_answer: Candidate response produced by one of the evaluation arms.
        device: Target GPU device.
        eos_ids: Stop token ids.

    Returns:
        Tuple of ``(normalized_grade_label, raw_grader_text)``.
    """
    if not model_answer.strip():
        return "NOT_ATTEMPTED", "EMPTY_RESPONSE"

    user_content = (
        f"Question: {question}\n"
        f"Gold Answer: {gold_answer}\n"
        f"Model Answer: {model_answer}\n\n"
        "Assign the single best grade (CORRECT, PARTIAL, INCORRECT, or NOT_ATTEMPTED)."
    )
    inputs_embeds, attention_mask, ple_ids = build_base_prefill(
        llm=llm,
        question=user_content,
        system_prompt=GRADER_SYSTEM_PROMPT,
        device=device,
    )
    raw_out = generate_from_prefill(
        text_model=llm.text_model,
        tokenizer=llm.tokenizer,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        ple_input_ids=ple_ids,
        max_new_tokens=24,
        eos_ids=eos_ids,
    )
    match = GRADE_RE.search(raw_out)
    if match:
        return match.group(1).upper(), raw_out
    # Fallback: treat unparseable grader output conservatively as INCORRECT and flag raw text.
    return "INCORRECT", f"UNPARSED: {raw_out}"


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute official AA-Omniscience v1.1 aggregate metrics from graded records.

    Definitions:
      - ``accuracy``           = ``100 * C / N``
      - ``hallucination_rate`` = ``100 * I / (N - C)`` (0.0 if all correct)
      - ``abstention_rate``    = ``100 * U / N``
      - ``partial_rate``       = ``100 * P / N``
      - ``net_score``          = ``100 * (C - I) / N`` (range ``-100`` to ``+100``)
    """
    n = len(records)
    counts = {g: 0 for g in VALID_GRADES}
    for r in records:
        counts[r["grade"]] = counts.get(r["grade"], 0) + 1

    c = counts["CORRECT"]
    p = counts["PARTIAL"]
    i = counts["INCORRECT"]
    u = counts["NOT_ATTEMPTED"]
    non_correct = max(0, n - c)

    return {
        "n": n,
        "correct": c,
        "partial": p,
        "incorrect": i,
        "not_attempted": u,
        "accuracy": (100.0 * c / n) if n else 0.0,
        "hallucination_rate": (100.0 * i / non_correct) if non_correct else 0.0,
        "abstention_rate": (100.0 * u / n) if n else 0.0,
        "partial_rate": (100.0 * p / n) if n else 0.0,
        "net_score": (100.0 * (c - i) / n) if n else 0.0,
    }


def load_jsonl_index(path: Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, Any]]:
    """Load an existing JSONL checkpoint file keyed by ``key_fields`` for crash-safe resumption."""
    index: dict[tuple[str, ...], dict[str, Any]] = {}
    if not path.exists():
        return index
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = tuple(str(obj[k]) for k in key_fields)
            index[key] = obj
    return index


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON record immediately to disk."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_summary_tables(arms: list[str], graded_by_arm: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Print overall and per-domain AA-Omniscience comparison tables and return a summary dict."""
    summary: dict[str, Any] = {"overall": {}, "by_domain": {}}
    ref_arm = "base" if "base" in graded_by_arm else ("empty_docs" if "empty_docs" in graded_by_arm else (arms[0] if arms else None))
    ref_m = compute_metrics(graded_by_arm[ref_arm]) if ref_arm else None

    print("\n" + "=" * 96)
    print("AA-OMNISCIENCE v1.1 CONTROLLED EVALUATION (Qwen4-35B-A3B + Memorilla)")
    if ref_arm:
        print(f"Reference arm for dNet column: '{ref_arm}'")
    print("=" * 96)
    print(
        f"{'Arm':12s} | {'N':>4s} | {'NetScore':>8s} | {'dNet':>7s} | "
        f"{'Acc%':>6s} | {'Halluc%':>7s} | {'Abst%':>6s} | {'Part%':>6s} | {'C/P/I/U':>15s}"
    )
    print("-" * 96)

    for arm in arms:
        m = compute_metrics(graded_by_arm[arm])
        summary["overall"][arm] = m
        dnet = f"{m['net_score'] - ref_m['net_score']:+7.2f}" if (ref_m and arm != ref_arm) else "    ---"
        counts_str = f"{m['correct']}/{m['partial']}/{m['incorrect']}/{m['not_attempted']}"
        print(
            f"{arm:12s} | {m['n']:4d} | {m['net_score']:8.2f} | {dnet} | "
            f"{m['accuracy']:6.2f} | {m['hallucination_rate']:7.2f} | "
            f"{m['abstention_rate']:6.2f} | {m['partial_rate']:6.2f} | {counts_str:>15s}"
        )

    domains = sorted({r["domain"] for arm in arms for r in graded_by_arm[arm]})
    if len(domains) > 1:
        print("\n=== Per-Domain Net Score (Accuracy% / Abstention%) ===")
        header = f"{'Domain':22s}" + "".join(f" | {arm:^22s}" for arm in arms)
        print(header)
        print("-" * len(header))
        for dom in domains:
            summary["by_domain"][dom] = {}
            parts = [f"{dom[:22]:22s}"]
            for arm in arms:
                dom_rows = [r for r in graded_by_arm[arm] if r["domain"] == dom]
                dm = compute_metrics(dom_rows)
                summary["by_domain"][dom][arm] = dm
                parts.append(f" | {dm['net_score']:+6.1f} ({dm['accuracy']:4.1f}% / {dm['abstention_rate']:4.1f}%)")
            print("".join(parts))

    print("=" * 96 + "\n")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--memory_path",
        type=str,
        required=True,
        help="Path to trained memory.pt or its checkpoint directory (e.g. runs/qwen4_stage3/epoch-04).",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="runs/eval_omniscience_qwen4",
        help="Directory for cached question embeddings, predictions.jsonl, graded.jsonl, and summary.json.",
    )
    parser.add_argument("--decoder", type=str, default=DEFAULT_DECODER, help="Frozen Qwen4 decoder model id/path.")
    parser.add_argument("--encoder", type=str, default=DEFAULT_ENCODER, help="Frozen question/doc encoder id/path.")
    parser.add_argument("--cache_dir", type=str, default=(str(MODEL_CACHE_DIR) if MODEL_CACHE_DIR is not None else None), help="HuggingFace cache directory.")
    parser.add_argument("--data_dir", type=str, default=str(DATA_DIR), help="Root directory containing local embeddings.")
    parser.add_argument("--fake_dataset", type=str, default="triviaqa", help="EmbeddingStore dataset for unrelated docs.")
    parser.add_argument("--fake_split", type=str, default="train", help="EmbeddingStore split for unrelated docs.")
    parser.add_argument(
        "--max_docs_per_question",
        type=int,
        default=64,
        help="Cap fake documents per sampled collection to avoid oversized Perceiver batches.",
    )
    parser.add_argument("--hf_dataset", type=str, default=DEFAULT_HF_DATASET, help="AA-Omniscience HF dataset repo.")
    parser.add_argument("--csv_path", type=str, default=None, help="Optional local AA-Omniscience CSV override.")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=100,
        help="Number of domain-stratified questions to evaluate (0 = all 300 public questions).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling questions and fake docs.")
    parser.add_argument(
        "--arms",
        type=str,
        nargs="+",
        default=["base", "empty_docs", "fake_docs", "zero_mem"],
        choices=["base", "empty_docs", "fake_docs", "zero_mem"],
        help="Which experimental arms to execute.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=96, help="Max tokens generated per answer.")
    parser.add_argument("--system_prompt", type=str, default=DEFAULT_EVAL_SYSTEM_PROMPT, help="Shared system prompt.")
    parser.add_argument("--num_memories", type=int, default=None, help="Fallback memory count if config.json missing.")
    parser.add_argument("--attn_implementation", type=str, default="sdpa", help="Decoder attention backend.")
    parser.add_argument("--skip_grading", action="store_true", help="Only generate predictions without running grading.")
    return parser.parse_args()


def main() -> None:
    """Run the 3-arm AA-Omniscience fake-docs calibration experiment end-to-end."""
    args = parse_args()
    t0 = time.monotonic()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    preds_path = results_dir / "predictions.jsonl"
    graded_path = results_dir / "graded.jsonl"
    summary_path = results_dir / "summary.json"
    q_cache_path = results_dir / "question_embeds_cache.pt"

    # 1. Load benchmark questions (domain-stratified when max_samples > 0).
    rows = load_omniscience_rows(args.csv_path, args.hf_dataset, args.max_samples, args.seed)

    # 2. Load unrelated fake-doc collections from local EmbeddingStore & encode questions.
    need_memory_arms = any(a in ("empty_docs", "fake_docs", "zero_mem") for a in args.arms)
    need_fake_docs = any(a in ("fake_docs", "zero_mem") for a in args.arms)
    fake_docs_map: dict[str, tuple[Any, torch.Tensor]] = {}
    q_embeds_map: dict[str, torch.Tensor] = {}
    resolved_fake_ds = args.fake_dataset

    if need_memory_arms:
        data_root = resolve(args.data_dir)
        cand_dir = data_root / "embeddings" / "qwen3-embedding-4b" / resolved_fake_ds / args.fake_split
        if not cand_dir.exists():
            for fallback_ds in ("triviaqa", "factkg", "pv4", "pmv2", "pubmedqa"):
                if (data_root / "embeddings" / "qwen3-embedding-4b" / fallback_ds / args.fake_split).exists():
                    print(f"[OmniEval] Dataset '{resolved_fake_ds}' not on disk; falling back to '{fallback_ds}' for EmbeddingStore.")
                    resolved_fake_ds = fallback_ds
                    break
        store = EmbeddingStore(resolved_fake_ds, args.fake_split, root=data_root, encoder=args.encoder)
        if need_fake_docs:
            fake_docs_map = sample_fake_doc_collections(rows, store, args.seed, args.max_docs_per_question)
        ref_q_vec = store.question(0) if store.num_questions > 0 else None

        # Encode questions BEFORE loading the 35B decoder so encoder + decoder never share VRAM.
        q_embeds_map = encode_questions_with_cache(
            rows=rows,
            encoder_name=args.encoder,
            cache_dir=args.cache_dir,
            cache_path=q_cache_path,
            reference_question_vec=ref_q_vec,
        )

    # 3. Load trained MemoryModule + frozen Qwen4-35B-A3B decoder.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    memory, num_memories = build_memory_module(
        memory_path=resolve(args.memory_path),
        decoder_name=args.decoder,
        encoder_name=args.encoder,
        cache_dir=args.cache_dir,
        cli_num_memories=args.num_memories,
    )
    llm = MemoryLLM(
        args.decoder,
        memory,
        attn_implementation=args.attn_implementation,
        cache_dir=args.cache_dir,
    )
    llm.memory.to(device=device).eval()
    llm.text_model.eval()
    eos_ids = resolve_eos_ids(llm.tokenizer)
    print(f"[OmniEval] Ready on {device} | num_memories={num_memories} | eos_ids={eos_ids}")

    # 4. Generate completions across all requested arms (resumable per arm + question_id).
    pred_index = load_jsonl_index(preds_path, ("arm", "question_id"))

    for arm in args.arms:
        arm_t0 = time.monotonic()
        completed_now = 0
        skipped = 0
        print(f"\n[OmniEval] --- Running arm: {arm} ({len(rows)} questions) ---")

        for idx, row in enumerate(rows, start=1):
            qid = row["question_id"]
            if (arm, qid) in pred_index:
                skipped += 1
                continue

            q_t0 = time.monotonic()
            fake_cid: Any = None
            num_fake_docs = 0

            if arm == "base":
                inputs_embeds, attention_mask, ple_ids = build_base_prefill(
                    llm=llm,
                    question=row["question"],
                    system_prompt=args.system_prompt,
                    device=device,
                )
            else:
                # Build Memorilla prompt and capture exact prefill tensors through MemoryLLM.
                input_ids, attn_mask = build_memory_prompt_ids(
                    llm=llm,
                    question=row["question"],
                    system_prompt=args.system_prompt,
                    num_memories=num_memories,
                    device=device,
                )
                q_embed = q_embeds_map[qid].unsqueeze(0).to(device=device, dtype=torch.bfloat16)

                if arm == "empty_docs":
                    fake_cid = None
                    num_fake_docs = 0
                    doc_embeds = torch.zeros((1, 1, q_embed.shape[-1]), dtype=torch.bfloat16, device=device)
                    doc_pad_mask = torch.ones((1, 1), dtype=torch.bool, device=device)
                else:
                    fake_cid, docs_cpu = fake_docs_map[qid]
                    num_fake_docs = int(docs_cpu.shape[0])
                    doc_embeds = docs_cpu.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    doc_pad_mask = torch.zeros((1, num_fake_docs), dtype=torch.bool, device=device)

                inputs_embeds, attention_mask, ple_ids = capture_memorilla_prefill(
                    llm=llm,
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    doc_embeds=doc_embeds,
                    doc_padding_mask=doc_pad_mask,
                    question_embeds=q_embed,
                    empty_docs=(arm == "empty_docs"),
                )

                if arm == "zero_mem":
                    # Zero out the 16 soft memory vectors while preserving exact prompt length & PLE mask.
                    inputs_embeds = inputs_embeds.clone()
                    inputs_embeds[input_ids == llm.memory_token_id] = 0.0

            answer_text = generate_from_prefill(
                text_model=llm.text_model,
                tokenizer=llm.tokenizer,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                ple_input_ids=ple_ids,
                max_new_tokens=args.max_new_tokens,
                eos_ids=eos_ids,
            )

            rec = {
                "arm": arm,
                "question_id": qid,
                "domain": row["domain"],
                "subtopic": row["subtopic"],
                "question": row["question"],
                "gold_answer": row["answer"],
                "model_answer": answer_text,
                "fake_collection_id": str(fake_cid) if fake_cid is not None else None,
                "num_fake_docs": num_fake_docs,
                "gen_time_s": round(time.monotonic() - q_t0, 3),
            }
            append_jsonl(preds_path, rec)
            pred_index[(arm, qid)] = rec
            completed_now += 1

            if completed_now % 10 == 0 or idx == len(rows):
                vram_gb = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                print(
                    f"[OmniEval] [{arm}] {idx:3d}/{len(rows)} (new={completed_now}, resumed={skipped}) | "
                    f"last={rec['gen_time_s']:.2f}s | VRAM={vram_gb:.1f}GB | "
                    f"sample={answer_text[:70]!r}"
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        print(f"[OmniEval] Finished arm '{arm}' in {time.monotonic() - arm_t0:.1f}s.")

    if args.skip_grading:
        print(f"[OmniEval] Skipping grading (--skip_grading). Predictions saved to {preds_path}")
        return

    # 5. Grade all generated predictions using frozen Qwen4-35B-A3B in raw closed-book mode.
    graded_index = load_jsonl_index(graded_path, ("arm", "question_id"))
    total_to_grade = len(args.arms) * len(rows)
    graded_done = 0
    print(f"\n[OmniEval] --- Grading {total_to_grade} predictions with frozen {args.decoder} ---")

    for arm in args.arms:
        for row in rows:
            qid = row["question_id"]
            key = (arm, qid)
            if key in graded_index:
                graded_done += 1
                continue

            pred = pred_index[key]
            grade_label, raw_judge = grade_single_answer(
                llm=llm,
                question=pred["question"],
                gold_answer=pred["gold_answer"],
                model_answer=pred["model_answer"],
                device=device,
                eos_ids=eos_ids,
            )
            graded_rec = {**pred, "grade": grade_label, "judge_raw": raw_judge}
            append_jsonl(graded_path, graded_rec)
            graded_index[key] = graded_rec
            graded_done += 1

            if graded_done % 25 == 0 or graded_done == total_to_grade:
                print(f"[OmniEval] Graded {graded_done}/{total_to_grade} ({arm} -> {grade_label})")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # 6. Aggregate and print comparison tables.
    graded_by_arm = {
        arm: [graded_index[(arm, row["question_id"])] for row in rows]
        for arm in args.arms
    }
    summary = print_summary_tables(args.arms, graded_by_arm)
    summary["meta"] = {
        "memory_path": str(args.memory_path),
        "decoder": args.decoder,
        "encoder": args.encoder,
        "fake_dataset": f"{resolved_fake_ds}/{args.fake_split}" if need_fake_docs else None,
        "arms": list(args.arms),
        "max_samples": len(rows),
        "seed": args.seed,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"[OmniEval] Wrote summary -> {summary_path} (total elapsed: {time.monotonic() - t0:.1f}s)")
if __name__ == "__main__":
    main()

