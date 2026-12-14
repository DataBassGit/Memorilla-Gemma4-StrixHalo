import json
import math
import os
import time
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def perform_qwen4_surgery(
    source_stage: str = "stage2",
    target_decoder: str = "nokeepai/Qwen4-35B-A3B-Unbound-FP8",
    force: bool = False,
) -> None:
    """
    Downloads the pretrained Stage 2 MemoryModule from memorilla/Memorilla-Qwen3-8B
    and resizes its output projection from Qwen3-8B (4096) to Qwen4-35B-A3B (2048).
    Perceiver cross-attention and latent slot weights (2560) are preserved verbatim.
    """
    t0 = time.monotonic()
    output_dir = "checkpoints/qwen4_warmstart"
    out_pt = os.path.join(output_dir, "memory.pt")
    complete_marker = os.path.join(output_dir, ".complete")
    force_run = force or (os.environ.get("MEMORILLA_FORCE_SURGERY", "0") == "1")

    if not force_run and os.path.exists(out_pt) and os.path.exists(complete_marker):
        size_mb = os.path.getsize(out_pt) / (1024 * 1024)
        print(f"=== [Resume] Warm-start checkpoint already exists at {out_pt} ({size_mb:.2f} MB); skipping ===")
        return

    print(f"=== Commencing Qwen4-35B Checkpoint Surgery from {source_stage}/ ===")
    ckpt_root = snapshot_download(
        repo_id="memorilla/Memorilla-Qwen3-8B",
        allow_patterns=[f"{source_stage}/*"],
    )
    stage_dir = os.path.join(ckpt_root, source_stage)

    pt_path = os.path.join(stage_dir, "memory.pt")
    safetensor_files = [f for f in os.listdir(stage_dir) if f.endswith(".safetensors")]

    if os.path.exists(pt_path):
        state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
        is_safetensors = False
    elif safetensor_files:
        state_dict = load_file(os.path.join(stage_dir, safetensor_files[0]))
        is_safetensors = True
    else:
        raise FileNotFoundError(f"No memory.pt or .safetensors found inside {stage_dir}")

    h_enc = 2560
    h_qwen3 = 4096
    h_qwen4 = 2048

    torch.manual_seed(23)
    new_state_dict = {}
    preserved_params = 0
    resized_params = 0

    for key, tensor in state_dict.items():
        if tensor.shape in [(h_qwen3, h_enc), (h_enc, h_qwen3)]:
            src_std = tensor.float().std().item()
            init_std = src_std if (1e-4 < src_std < 0.2) else (1.0 / math.sqrt(h_enc))
            resized = torch.randn(h_qwen4, h_enc, dtype=tensor.dtype) * init_std
            new_tensor = resized if tensor.shape[0] == h_qwen3 else resized.T.contiguous()
            new_state_dict[key] = new_tensor
            resized_params += new_tensor.numel()
            print(
                f"  [surgery] Resized projector: {key} {tuple(tensor.shape)} -> {tuple(new_tensor.shape)} "
                f"| src_std={src_std:.5f}, actual_std={new_tensor.float().std().item():.5f}"
            )
        elif tensor.shape == (h_qwen3,):
            new_state_dict[key] = torch.zeros(h_qwen4, dtype=tensor.dtype)
            resized_params += h_qwen4
            print(f"  [surgery] Reset projector bias/norm: {key} {tuple(tensor.shape)} -> ({h_qwen4},)")
        else:
            new_state_dict[key] = tensor.clone()
            preserved_params += tensor.numel()

    os.makedirs(output_dir, exist_ok=True)
    tmp_pt = out_pt + ".tmp"
    torch.save(new_state_dict, tmp_pt)
    os.replace(tmp_pt, out_pt)
    if is_safetensors:
        out_st = os.path.join(output_dir, safetensor_files[0])
        tmp_st = out_st + ".tmp"
        save_file(new_state_dict, tmp_st)
        os.replace(tmp_st, out_st)

    src_cfg = os.path.join(stage_dir, "config.json")
    if os.path.exists(src_cfg):
        with open(src_cfg, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
        for dim_key in ("decoder_hidden_size", "output_dim", "llm_hidden_size", "d_model"):
            if dim_key in cfg_data and cfg_data[dim_key] == h_qwen3:
                cfg_data[dim_key] = h_qwen4
        for dec_key in ("decoder", "decoder_model"):
            if dec_key in cfg_data:
                cfg_data[dec_key] = target_decoder
        out_cfg = os.path.join(output_dir, "config.json")
        tmp_cfg = out_cfg + ".tmp"
        with open(tmp_cfg, "w", encoding="utf-8") as f:
            json.dump(cfg_data, f, indent=2)
        os.replace(tmp_cfg, out_cfg)
        print("  [config]  Updated module metadata: config.json")

    with open(complete_marker, "w", encoding="utf-8") as f:
        f.write(f"source_stage={source_stage}\nh_qwen4={h_qwen4}\ntarget_decoder={target_decoder}\n")

    size_mb = os.path.getsize(out_pt) / (1024 * 1024)
    print(
        f"Structural conversion complete: {out_pt} ({size_mb:.2f} MB) | "
        f"Preserved Perceiver: {preserved_params / 1e6:.2f}M, Resized Projector: {resized_params / 1e6:.2f}M | "
        f"Elapsed: {time.monotonic() - t0:.2f}s"
    )


if __name__ == "__main__":
    perform_qwen4_surgery("stage2")
