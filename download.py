"""Modal download entry for MiniMax-H3 (tela engine).

Run:
  modal run download.py::download

Fetches what deploy.py's tela renders read onto the shared ``models`` volume,
in the ComfyUI layout tela's ``--models`` root expects, under /models/comfyui:

  diffusion_models/  H3 FL2VA + Ref2VA pruned int8 convrot (21 GB each)
  text_encoders/     Qwen3-VL-32B H3 encoder, NVFP4-AWQ (15.7 GB, Blackwell)
  vae/               video VAE int8 convrot (tela decodes with it) + audio VAE
  loras/             LightX2V Turbo 8-step 768p (FL2VA) + Pika H3 Flex
                     6-step (Ref2VA), ~2 GB each

Files left on the volume by the old ComfyUI build (PDD / pi-H3 LoRAs, the
fp16 video VAE) are not needed any more and are not deleted.
"""

from __future__ import annotations

import os
from typing import Any

import modal

_cfg: dict[str, Any] = {}

COMFY_MODELS = "/models/comfyui"

_TE_FILE = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"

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
    # tela decodes with the int8 build (it bundles the full-precision
    # encoder too); the fp16 file is an encoder-only override to tela.
    (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "vae",
        "minimax_h3_video_vae_int8_convrot.safetensors",
    ),
    (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "vae",
        "minimax_h3_audio_vae_fp32.safetensors",
    ),
    # FL2VA fast path: LightX2V Turbo 8-step, 768p-trained (Apache-2.0).
    (
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
        "loras",
        "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
    ),
    # Ref2VA fast path: Pika H3 Flex 6-step (MiniMax H3 community licence),
    # ComfyUI export, saved under the name tela's recipes use.
    (
        "Pika-Labs/Pika-H3-Flex",
        "comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors",
        "loras",
        "pika_h3_flex_ref2va_v1_bf16.safetensors",
    ),
]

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
    _download.remote(MODELS)
