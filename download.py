"""Modal download entry for MiniMax-H3 (ComfyUI native path).

Run:
  modal run download.py::download

Fetches the Comfy-Org optimized MiniMax-H3 weights onto the shared ``models``
volume, laid out as ComfyUI model dirs under /models/comfyui:

  diffusion_models/  H3 FL2VA + Ref2VA packed DiT (pruned int8 convrot, 21 GB each)
  text_encoders/     Qwen3-VL-32B H3 encoder (nvfp4 awq 15.7 GB or int8 27.1 GB)
  vae/               H3 video VAE (fp16, 5.2 GB) + audio VAE (fp32, 0.6 GB)
  loras/             pi-H3 1.5 DWD adapters (2- and 4-step, int8 convrot,
                     2.2 GB each; the FL2VA default) + LightX2V Turbo
                     distill LoRAs + Alibaba PAI PDD Acc LoRAs (ComfyUI
                     exports, ~1.7-2.0 GB each); with H3_VSA=1 also the
                     FastH3 VSA gate for H3_ATTN=vsa (3.6 GB)

Comfy-Org/MiniMax-H3 is public; HF_TOKEN is only needed if it becomes gated.
Set H3_TEXT_ENCODER_VARIANT=nvfp4 (default int8) to fetch the NVFP4 text
encoder instead — Blackwell-only, pair with H3_GPU=B200.
"""

from __future__ import annotations

import os
from typing import Any

import modal

_cfg: dict[str, Any] = {}

COMFY_MODELS = "/models/comfyui"

_TE_FILES = {
    "nvfp4": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "int8": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
}
_TE_VARIANT = (os.environ.get("H3_TEXT_ENCODER_VARIANT") or "nvfp4").strip().lower()
_TE_FILE = _TE_FILES.get(_TE_VARIANT, _TE_FILES["int8"])

# (repo_id, path-in-repo, comfyui-subdir, flat-dest-name)
# Filenames must match the graph builder in deploy.py exactly.
MODELS = [
    (
        "Comfy-Org/MiniMax-H3",
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "diffusion_models",
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "diffusion_models",
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        f"text_encoders/{_TE_FILE}",
        "text_encoders",
        _TE_FILE,
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae",
        "minimax_h3_video_vae_fp16.safetensors",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "vae",
        "minimax_h3_audio_vae_fp32.safetensors",
    ),
    # LightX2V Turbo distill LoRAs (Apache-2.0), native ComfyUI key layout —
    # loaded by deploy.py's LoraLoaderModelOnly when H3_TURBO / H3_TURBO_REF
    # is set. Downloaded unconditionally (~4 GB) so flipping needs no re-run.
    (
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    ),
    (
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
        "loras",
        "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    ),
    # 768p-trained FL2VA build (2026-08-27): same 8 distillation steps as the
    # 544p one but trained at 1344x768, which is exactly this plugin's output
    # canvas, so no resolution extrapolation. Needs video shift 6 — deploy.py
    # derives that from the filename. This is the H3_TURBO default.
    (
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
    ),
    # Alibaba PAI PDD Acc LoRAs (8 NFE for FL2VA *and* Ref2VA), in Kijai's
    # ComfyUI-layout conversion of the pruned variants — the upstream files
    # are diffusers-layout and target the full checkpoints. Used when the
    # deploy sets H3_PDD=1.
    (
        "Kijai/MiniMax-H3-experimental",
        "loras/MiniMax-H3-FL2VA-Acc-8Step_pruned_comfy.safetensors",
        "loras",
        "MiniMax-H3-FL2VA-Acc-8Step_pruned_comfy.safetensors",
    ),
    (
        "Kijai/MiniMax-H3-experimental",
        "loras/MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy.safetensors",
        "loras",
        "MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy.safetensors",
    ),
]

# pi-H3 1.5 DWD adapters (Lakonik/pi-H3, MiniMax H3 community licence),
# the FL2VA default (H3_PI). int8 convrot builds that match the pruned int8
# FL2VA base; both step counts so the per-run pi_steps switch needs no re-run.
for _steps in (2, 4):
    _name = f"pi_h3_1_5_{_steps}step_dwd_adapter_int8_convrot.safetensors"
    MODELS.append(("Lakonik/pi-H3", _name, "loras", _name))

# FastH3's 50 trained VSA gate matrices (3.6 GB), extracted from FastVideo's
# VSA-DataFree checkpoint (FastVideo licence). Only the experimental
# H3_ATTN=vsa backend reads it, so it is fetched on request: H3_VSA=1.
if (os.environ.get("H3_VSA") or "").strip().lower() in ("1", "true", "on"):
    MODELS.append(
        (
            "barelymining/ComfyUI-MiniMax-H3-FastVideo",
            "fasth3_vsa_gate.safetensors",
            "loras",
            "fasth3_vsa_gate.safetensors",
        )
    )

volume_name = str(_cfg.get("volumeName") or "models")
volume = modal.Volume.from_name(volume_name, create_if_missing=True)

model_downloader = modal.App("model_downloader")

_download_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub>=0.34.0,<1.0"
)


@model_downloader.function(
    image=_download_image,
    volumes={"/models": volume},
    timeout=7200,
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def _download(models: list[tuple[str, str, str, str]]) -> None:
    import shutil

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    token = os.environ.get("HF_TOKEN") or None

    for repo, path, subdir, name in models:
        dest_dir = os.path.join(COMFY_MODELS, subdir)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, name)
        if os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000:
            print(f"skip (exists): {subdir}/{name}")
            continue
        print(f"Downloading {repo}/{path} ...")
        try:
            src = hf_hub_download(repo_id=repo, filename=path, token=token)
        except GatedRepoError as e:
            raise RuntimeError(
                f"{repo} is gated and this HF_TOKEN is not authorized. Open "
                f"https://huggingface.co/{repo}, accept the license, then re-run."
            ) from e
        shutil.copyfile(src, dest)
        print(f"  got {subdir}/{name} ({os.path.getsize(dest) // (1024 * 1024)} MB)")
        # Commit after each large file so a later failure doesn't re-download it.
        volume.commit()

    print("Done.")


@model_downloader.local_entrypoint()
def download() -> None:
    # The MODELS list is resolved locally (H3_TEXT_ENCODER_VARIANT from the
    # caller's env) and passed in, so the remote function needs no env mirroring.
    _download.remote(MODELS)
