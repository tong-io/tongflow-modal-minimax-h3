"""Modal deploy entry for MiniMax-H3 on the tela engine.

MiniMax-H3 is a 33B omni-modal DiT that generates video with native stereo
audio (24 fps, ~5-15 s). This plugin runs it with tela (sfumato-ai/tela), a
C++20/CUDA inference engine for the H3 family, on the Comfy-Org optimized
weights (pruned int8 convrot), and serves six video slots from the two task
checkpoints:

- FL2VA: ``text-gen-video`` (no image), ``image-gen-video`` (first frame),
  ``image-image-gen-video`` (first+last frame).
- Ref2VA: ``images-gen-video`` (<=9 images), ``audio-image-gen-video``
  (image + voice), ``refs-gen-video`` (omni-reference: <=9 images + <=3 videos
  + <=3 audio clips, <=12 files).

Each request runs one ``tela render`` process, so nothing outlives the call
but the container itself (scaledown 2 s). Sampling follows tela's documented
recipes: Ref2VA on the Pika H3 Flex 6-step LoRA (lcm, Pika knots), FL2VA on
the LightX2V Turbo 8-step 768p LoRA (euler, shift 6/3, turbo knots), both
with tela's Spark sparse attention. The Advanced "fast" toggle drops the LoRA
for the 25-step base schedule.

tela supports RTX 30/40/50 and RTX PRO 6000 class GPUs (sm_86 / sm_89 /
sm_120) only — not A100/H100/B200 — so the GPU is the RTX PRO 6000 (96 GB).

Licence note: tela is BUSL-1.1. Production use is free for individuals and
entities under USD 1M in revenue/funding; running it on behalf of a third
party at or above that needs a commercial licence from Sfumato AI.

Prompting: Ref2VA prompts address references as <Picture i> / <Video k> /
<Audio j> (1-based, in connection order); dialogue uses <d>[Lang] ...</d>.
FL2VA keyframes are unlabeled: never write <Picture 1> for them.

Env knobs (read when `modal deploy` runs and baked into the image via
_DEPLOY_ENV — Modal re-imports this module in the container, where the
deploy shell's environment is absent):
  H3_SHORT_EDGE   canvas short edge, default 768 (model native).
  H3_STEPS        base (non-distilled) steps, default 25.

Deploy:           modal deploy deploy.py
Download weights: modal run download.py::download
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import modal
from tongflow import deploy
from tongflow.models.audio_image_gen_video import (
    AudioImageGenVideoInput,
    AudioImageGenVideoOutput,
)
from tongflow.models.image_gen_video import ImageGenVideoInput, ImageGenVideoOutput
from tongflow.models.image_image_gen_video import (
    ImageImageGenVideoInput,
    ImageImageGenVideoOutput,
)
from tongflow.models.images_gen_video import ImagesGenVideoInput, ImagesGenVideoOutput
from tongflow.models.refs_gen_video import RefsGenVideoInput, RefsGenVideoOutput
from tongflow.models.text_gen_video import TextGenVideoInput, TextGenVideoOutput
from tongflow.node_slots import NodeSlots
from tongflow.protocol import asset, prompt_media_to_bytes
from tongflow.slots import current_params, node_slot


def _adv(name: str, default):
    """Advanced-section override (``TONGFLOW_SLOT_PARAMS``) or the plugin default."""
    v = current_params().get(name)
    if v is None:
        return default
    if isinstance(default, bool):
        return bool(v)
    if isinstance(default, int):
        return int(v)
    if isinstance(default, float):
        return float(v)
    return v

# Per-run knobs offered under the node's collapsed "Advanced" section.
# Pure literal (the platform scanner reads it by AST, never imports this
# module). Values reach the handlers via current_params(); an untouched
# control is absent there and falls back to the plugin default.
TONGFLOW_SLOT_PARAMS = {
    "text-gen-video": {
        "fast": {"type": "boolean", "default": True, "label": "Fast sampling", "description": "Turbo 8-step LoRA. Off = 25-step base sampling (slower, sometimes finer)."},
        "steps": {"type": "integer", "default": 25, "min": 8, "max": 50, "label": "Steps (base)", "description": "Used when fast sampling is off."},
        "spark": {"type": "boolean", "default": True, "label": "Sparse attention", "description": "Spark sparse attention. Off = dense (slower, quality reference)."},
    },
    "image-gen-video": {
        "fast": {"type": "boolean", "default": True, "label": "Fast sampling", "description": "Turbo 8-step LoRA. Off = 25-step base sampling (slower, sometimes finer)."},
        "steps": {"type": "integer", "default": 25, "min": 8, "max": 50, "label": "Steps (base)", "description": "Used when fast sampling is off."},
        "spark": {"type": "boolean", "default": True, "label": "Sparse attention", "description": "Spark sparse attention. Off = dense (slower, quality reference)."},
    },
    "image-image-gen-video": {
        "fast": {"type": "boolean", "default": True, "label": "Fast sampling", "description": "Turbo 8-step LoRA. Off = 25-step base sampling (slower, sometimes finer)."},
        "steps": {"type": "integer", "default": 25, "min": 8, "max": 50, "label": "Steps (base)", "description": "Used when fast sampling is off."},
        "spark": {"type": "boolean", "default": True, "label": "Sparse attention", "description": "Spark sparse attention. Off = dense (slower, quality reference)."},
    },
    "images-gen-video": {
        "fast": {"type": "boolean", "default": True, "label": "Fast sampling", "description": "Pika 6-step LoRA. Off = 25-step base sampling (slower, sometimes finer)."},
        "steps": {"type": "integer", "default": 25, "min": 8, "max": 50, "label": "Steps (base)", "description": "Used when fast sampling is off."},
        "spark": {"type": "boolean", "default": True, "label": "Sparse attention", "description": "Spark sparse attention. Off = dense (slower, quality reference)."},
    },
    "audio-image-gen-video": {
        "fast": {"type": "boolean", "default": True, "label": "Fast sampling", "description": "Pika 6-step LoRA. Off = 25-step base sampling (slower, sometimes finer)."},
        "steps": {"type": "integer", "default": 25, "min": 8, "max": 50, "label": "Steps (base)", "description": "Used when fast sampling is off."},
        "spark": {"type": "boolean", "default": True, "label": "Sparse attention", "description": "Spark sparse attention. Off = dense (slower, quality reference)."},
    },
    "refs-gen-video": {
        "fast": {"type": "boolean", "default": True, "label": "Fast sampling", "description": "Pika 6-step LoRA. Off = 25-step base sampling (slower, sometimes finer)."},
        "steps": {"type": "integer", "default": 25, "min": 8, "max": 50, "label": "Steps (base)", "description": "Used when fast sampling is off."},
        "spark": {"type": "boolean", "default": True, "label": "Sparse attention", "description": "Spark sparse attention. Off = dense (slower, quality reference)."},
    },
}

# Slots this plugin is the default implementation of. The other five video
# slots stay with the Seedance (bytedance) plugin.
TONGFLOW_DEFAULT_SLOTS = ["refs-gen-video"]

# tela release, pinned by version and archive digest (from the release's
# SHA256SUMS). The cu128 build needs an NVIDIA driver with CUDA 12.8+.
TELA_VERSION = "v0.5.19"
TELA_ASSET = "tela-linux-x86_64-cu128.tar.gz"
TELA_SHA256 = "7fd1f117f3f619058e6d86b8c389a71c56271dc58f3aa4a9870f97fe5a597e65"
TELA_HOME = "/opt/tela"
TELA = f"{TELA_HOME}/bin/tela"

GPU = "RTX-PRO-6000"
SHORT_EDGE = int(os.environ.get("H3_SHORT_EDGE") or 768)
STEPS = int(os.environ.get("H3_STEPS") or 25)

COMFY_MODELS = "/models/comfyui"   # shared volume layout, read by --models
WORK = "/tmp/h3"

FL2VA_CKPT = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
REF2VA_CKPT = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
# tela's documented distill recipes (skills/tela/tasks/minimax-h3, docs/cli.md).
TURBO_LORA = "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
TURBO_KNOTS = "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"
PIKA_LORA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
# Required on the volume: the video VAE must be the int8 convrot build (it
# carries the decoder tela uses; the fp16 file is encoder-only to tela).
REQUIRED_FILES = (
    f"diffusion_models/{FL2VA_CKPT}",
    f"diffusion_models/{REF2VA_CKPT}",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax_h3_video_vae_int8_convrot.safetensors",
    "vae/minimax_h3_audio_vae_fp32.safetensors",
    f"loras/{TURBO_LORA}",
    f"loras/{PIKA_LORA}",
)

FPS = 24
DIM_ALIGN = 32
# Frame count lives on the model's 17k+5 grid; trained range is 124-362 frames
# (~5.2-15.1 s). Requests outside the range are clamped, then snapped up.
MIN_FRAMES = 124
MAX_FRAMES = 362
DEFAULT_FRAMES = 124

# Ref2VA reference caps (model card): <=9 images, <=3 videos, <=3 audio clips,
# <=12 files total; audio must accompany an image or video.
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3
MAX_REF_TOTAL = 12

# Snapshot of the H3_* knobs as the deploy shell saw them, baked into the
# image below so the constants above resolve identically in the container.
_DEPLOY_ENV = {k: v for k, v in os.environ.items() if k.startswith("H3_")}

volume = modal.Volume.from_name("models", create_if_missing=True)

app = modal.App(Path(__file__).resolve().parent.name)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ffmpeg")
    .run_commands(
        f"curl -fsSL --retry 3 -o /tmp/tela.tar.gz "
        f"https://github.com/sfumato-ai/tela/releases/download/{TELA_VERSION}/{TELA_ASSET}",
        f"echo '{TELA_SHA256}  /tmp/tela.tar.gz' | sha256sum -c -",
        f"mkdir -p {TELA_HOME} && tar -xzf /tmp/tela.tar.gz -C {TELA_HOME} && rm /tmp/tela.tar.gz",
        # Fail the build if the binary cannot even start (missing shared libs).
        f"{TELA} --help > /dev/null",
    )
    .pip_install("tongflow==1.1.1", "fastapi[standard]")
    # Keep last so flipping a knob rebuilds one layer.
    .env({"HF_HOME": "/models/hf", "TELA_OVERWRITE": "1",
          "TELA_CACHE": f"{WORK}/cache", "NO_COLOR": "1", **_DEPLOY_ENV})
)

with image.imports():
    import subprocess
    import time
    import uuid


def _maybe_bytes(val: object) -> Optional[bytes]:
    if val is None:
        return None
    try:
        return prompt_media_to_bytes(val)
    except (TypeError, ValueError):
        return None


def _frames_from_duration(duration: object) -> int:
    """Seconds -> frame count on the 17k+5 grid, clamped to the trained range."""
    try:
        seconds = float(duration) if duration is not None else 0.0
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds <= 0:
        return DEFAULT_FRAMES
    n = max(MIN_FRAMES, round(seconds * FPS))
    n = min(n, MAX_FRAMES)
    while n % 17 != 5:
        n += 1
    return min(n, MAX_FRAMES)


def _canvas(width: object, height: object) -> tuple[int, int]:
    """SHORT_EDGE-short-side canvas with the model's area cap, per-axis round
    to 32. Only the aspect ratio of the requested width/height is used."""
    try:
        w = int(width) if width else 0
        h = int(height) if height else 0
    except (TypeError, ValueError):
        w = h = 0
    if w <= 0 or h <= 0:
        w, h = 16, 9
    ratio = w / h
    if ratio >= 1.0:
        nom_w, nom_h = SHORT_EDGE * ratio, float(SHORT_EDGE)
    else:
        nom_w, nom_h = float(SHORT_EDGE), SHORT_EDGE / ratio
    max_pixels = SHORT_EDGE * round(SHORT_EDGE * 1344 / 768)
    if nom_w * nom_h > max_pixels:
        s = (max_pixels / (nom_w * nom_h)) ** 0.5
        nom_w, nom_h = nom_w * s, nom_h * s
    return (
        max(DIM_ALIGN, round(nom_w / DIM_ALIGN) * DIM_ALIGN),
        max(DIM_ALIGN, round(nom_h / DIM_ALIGN) * DIM_ALIGN),
    )


def _seed(value: object) -> int:
    try:
        return int(value) if value is not None else 42
    except (TypeError, ValueError):
        return 42


_AUDIO_EXT = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/mpeg": "mp3", "audio/flac": "flac"}


def _sampling_args(fl2va: bool) -> list[str]:
    """Checkpoint, LoRA and schedule flags for one render (tela recipes)."""
    args = ["--checkpoint", FL2VA_CKPT if fl2va else REF2VA_CKPT,
            "--quant", "dit=int8", "--quant", "vae-video-dec=int8",
            "--spark", "on" if _adv("spark", True) else "off", "--cfg", "1.0"]
    if not _adv("fast", True):
        return args + ["--lora", "none", "--sampler", "euler",
                       "--steps", str(_adv("steps", STEPS)), "--shift", "6/3"]
    if fl2va:
        return args + ["--lora", f"{TURBO_LORA}:1.0:fold", "--sampler", "euler",
                       "--shift", "6/3", "--knots", TURBO_KNOTS]
    return args + ["--lora", f"{PIKA_LORA}:1.0:fold", "--sampler", "lcm",
                   "--knots", PIKA_KNOTS]


@deploy
@app.cls(
    image=image,
    gpu=GPU,
    volumes={"/models": volume},
    timeout=3600,
    scaledown_window=2,
)
class Inference:
    @modal.enter()
    def _boot(self) -> None:
        missing = [f for f in REQUIRED_FILES
                   if not os.path.isfile(os.path.join(COMFY_MODELS, f))]
        if missing:
            raise RuntimeError(
                "missing from the models volume: " + ", ".join(missing)
                + " — run `modal run download.py::download` first"
            )
        res = subprocess.run([TELA, "doctor", "--models", COMFY_MODELS],
                             capture_output=True, text=True, timeout=120)
        print(f"[h3-timing] tela {TELA_VERSION} doctor rc={res.returncode}\n"
              + (res.stdout + res.stderr)[-2000:], flush=True)

    # ── input staging ──────────────────────────────────────────────────

    def _job_dir(self) -> str:
        d = os.path.join(WORK, uuid.uuid4().hex)
        os.makedirs(d, exist_ok=True)
        return d

    @staticmethod
    def _write(path: str, data: bytes) -> str:
        with open(path, "wb") as f:
            f.write(data)
        return path

    @staticmethod
    def _media_duration(path: str) -> float:
        try:
            res = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "csv=p=0", path],
                capture_output=True, text=True, timeout=30,
            )
            return float((res.stdout or "0").strip())
        except Exception:
            return 0.0

    def _stage_audio(self, job: str, idx: int, aud) -> str:
        ext = _AUDIO_EXT.get((getattr(aud, "mime", None) or "").lower(), "mp3")
        return self._write(os.path.join(job, f"ref_aud_{idx}.{ext}"),
                           prompt_media_to_bytes(aud))

    # ── render ─────────────────────────────────────────────────────────

    def _render(self, job: str, kind: str, text: str, width, height, frames: int,
                seed, media_args: list[str]) -> tuple[bool, object]:
        """Run one tela render; (True, mp4 bytes) or (False, error text)."""
        w, h = _canvas(width, height)
        prompt_file = self._write(os.path.join(job, "prompt.txt"),
                                  (text or "").strip().encode())
        out = os.path.join(job, "out.mp4")
        cmd = [TELA, "render", "--models", COMFY_MODELS,
               *_sampling_args(fl2va=kind == "fl2va"),
               *media_args,
               "--size", f"{w}x{h}", "--frames", str(frames),
               "--audio", "generate", "--seed", str(_seed(seed)),
               "--prompt", f"@{prompt_file}", "-o", out]
        print(f"[h3-timing] request {kind} {w}x{h} {frames}f "
              f"fast={_adv('fast', True)} spark={_adv('spark', True)}", flush=True)
        t0 = time.monotonic()
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=job,
                             timeout=3300)
        log = (res.stdout or "") + (res.stderr or "")
        print(f"[h3-timing] tela rc={res.returncode} wall={time.monotonic() - t0:.0f}s\n"
              + log[-1500:], flush=True)
        if res.returncode != 0 or not os.path.isfile(out):
            return False, f"tela render failed (rc={res.returncode}):\n{log[-3000:]}"
        with open(out, "rb") as f:
            return True, f.read()

    def _fl2va(self, text, width, height, duration, seed,
               first: Optional[bytes], last: Optional[bytes]):
        job = self._job_dir()
        media: list[str] = []
        if first:
            media += ["--first-frame", self._write(os.path.join(job, "first.png"), first)]
        if last:
            media += ["--last-frame", self._write(os.path.join(job, "last.png"), last)]
        return self._render(job, "fl2va", text, width, height,
                            _frames_from_duration(duration), seed, media)

    def _ref2va(self, text, width, height, frames, seed, images: list[bytes],
                videos: list[bytes], audios: list, job: Optional[str] = None) -> tuple:
        """References in tela's --ref order: images, then videos, then audio —
        the same 1-based <Picture i> / <Video k> / <Audio j> numbering the
        slots document. A video's own soundtrack enters as an <Audio> too."""
        job = job or self._job_dir()
        media: list[str] = []
        for i, b in enumerate(images):
            media += ["--ref", self._write(os.path.join(job, f"ref_img_{i}.png"), b) + ":0.92mp"]
        for i, b in enumerate(videos):
            media += ["--ref", self._write(os.path.join(job, f"ref_vid_{i}.mp4"), b)]
        for i, a in enumerate(audios):
            media += ["--ref", a if isinstance(a, str) else self._stage_audio(job, i, a)]
        return self._render(job, "ref2va", text, width, height, frames, seed, media)

    # ── FL2VA slots ────────────────────────────────────────────────────

    @modal.method()
    @node_slot(NodeSlots.TEXT_GEN_VIDEO)
    def text_gen_video(self, input: TextGenVideoInput) -> TextGenVideoOutput:
        if not (input.text or "").strip():
            return TextGenVideoOutput(success=False, error="Missing text prompt")
        ok, res = self._fl2va(input.text, input.width, input.height,
                              input.duration, input.seed, None, None)
        if ok:
            return TextGenVideoOutput(success=True, video=asset(res, mime="video/mp4"))
        return TextGenVideoOutput(success=False, error=str(res))

    @modal.method()
    @node_slot(NodeSlots.IMAGE_GEN_VIDEO)
    def image_gen_video(self, input: ImageGenVideoInput) -> ImageGenVideoOutput:
        if not (input.text or "").strip():
            return ImageGenVideoOutput(success=False, error="Missing text prompt")
        img = _maybe_bytes(input.image)
        if not img:
            return ImageGenVideoOutput(success=False, error="Missing image")
        ok, res = self._fl2va(input.text, input.width, input.height,
                              input.duration, input.seed, img, None)
        if ok:
            return ImageGenVideoOutput(success=True, video=asset(res, mime="video/mp4"))
        return ImageGenVideoOutput(success=False, error=str(res))

    @modal.method()
    @node_slot(NodeSlots.IMAGE_IMAGE_GEN_VIDEO)
    def image_image_gen_video(
        self, input: ImageImageGenVideoInput
    ) -> ImageImageGenVideoOutput:
        if not (input.text or "").strip():
            return ImageImageGenVideoOutput(success=False, error="Missing text prompt")
        first = _maybe_bytes(input.image)
        last = _maybe_bytes(input.end_image)
        if not first or not last:
            return ImageImageGenVideoOutput(
                success=False, error="Missing first or last frame image"
            )
        ok, res = self._fl2va(input.text, input.width, input.height,
                              input.duration, input.seed, first, last)
        if ok:
            return ImageImageGenVideoOutput(
                success=True, video=asset(res, mime="video/mp4")
            )
        return ImageImageGenVideoOutput(success=False, error=str(res))

    # ── Ref2VA slots ───────────────────────────────────────────────────

    @modal.method()
    @node_slot(NodeSlots.IMAGES_GEN_VIDEO)
    def images_gen_video(self, input: ImagesGenVideoInput) -> ImagesGenVideoOutput:
        if not (input.text or "").strip():
            return ImagesGenVideoOutput(success=False, error="Missing text prompt")
        images = [b for b in (_maybe_bytes(a) for a in input.images or []) if b]
        if not images:
            return ImagesGenVideoOutput(success=False, error="Missing reference images")
        if len(images) > MAX_REF_IMAGES:
            return ImagesGenVideoOutput(
                success=False, error=f"Too many reference images (max {MAX_REF_IMAGES})"
            )
        ok, res = self._ref2va(input.text, input.width, input.height,
                               _frames_from_duration(input.duration), input.seed,
                               images, [], [])
        if ok:
            return ImagesGenVideoOutput(success=True, video=asset(res, mime="video/mp4"))
        return ImagesGenVideoOutput(success=False, error=str(res))

    @modal.method()
    @node_slot(NodeSlots.AUDIO_IMAGE_GEN_VIDEO)
    def audio_image_gen_video(
        self, input: AudioImageGenVideoInput
    ) -> AudioImageGenVideoOutput:
        img = _maybe_bytes(input.image)
        if not img:
            return AudioImageGenVideoOutput(success=False, error="Missing image")
        if input.audio is None or not _maybe_bytes(input.audio):
            return AudioImageGenVideoOutput(success=False, error="Missing audio")
        # This slot has no duration field: follow the audio clip's length.
        job = self._job_dir()
        aud = self._stage_audio(job, 0, input.audio)
        frames = _frames_from_duration(self._media_duration(aud))
        text = (input.text or "").strip() or (
            "The character in <Picture 1> speaks with the voice from <Audio 1>."
        )
        ok, res = self._ref2va(text, input.width, input.height, frames, 42,
                               [img], [], [aud], job=job)
        if ok:
            return AudioImageGenVideoOutput(
                success=True, video=asset(res, mime="video/mp4")
            )
        return AudioImageGenVideoOutput(success=False, error=str(res))

    @modal.method()
    @node_slot(NodeSlots.REFS_GEN_VIDEO)
    def refs_gen_video(self, input: RefsGenVideoInput) -> RefsGenVideoOutput:
        if not (input.text or "").strip():
            return RefsGenVideoOutput(success=False, error="Missing text prompt")
        images = [b for b in (_maybe_bytes(a) for a in input.images or []) if b]
        videos = [b for b in (_maybe_bytes(a) for a in input.videos or []) if b]
        audios = [a for a in (input.audios or []) if _maybe_bytes(a)]
        if not images and not videos:
            return RefsGenVideoOutput(
                success=False,
                error="At least one reference image or video is required; "
                      "audio cannot be the only reference",
            )
        if (len(images) > MAX_REF_IMAGES or len(videos) > MAX_REF_VIDEOS
                or len(audios) > MAX_REF_AUDIOS
                or len(images) + len(videos) + len(audios) > MAX_REF_TOTAL):
            return RefsGenVideoOutput(
                success=False,
                error=f"Too many references: up to {MAX_REF_IMAGES} images, "
                      f"{MAX_REF_VIDEOS} videos and {MAX_REF_AUDIOS} audio clips "
                      f"({MAX_REF_TOTAL} files total)",
            )
        ok, res = self._ref2va(input.text, input.width, input.height,
                               _frames_from_duration(input.duration), input.seed,
                               images, videos, audios)
        if ok:
            return RefsGenVideoOutput(success=True, video=asset(res, mime="video/mp4"))
        return RefsGenVideoOutput(success=False, error=str(res))

    @modal.fastapi_endpoint(method="GET", label=f"{Path(__file__).resolve().parent.name}-serve")
    def serve(self, taskId: str = "", token: str = "", origin: str = ""):
        from fastapi.responses import StreamingResponse
        from tongflow import serve_stream_from_spec

        return StreamingResponse(
            serve_stream_from_spec(
                origin, taskId, token, __file__,
                invoke=lambda m, inp: getattr(self, m).local(inp),
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Access-Control-Allow-Origin": "*"},
        )
