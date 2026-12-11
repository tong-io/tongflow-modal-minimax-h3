"""Modal deploy entry for MiniMax-H3 (headless ComfyUI, native nodes + sparse attention).

MiniMax-H3 is a 33B omni-modal DiT that generates video with native stereo
audio (24 fps, 768-short-edge, ~5-15 s). ComfyUI >= v0.30.0 ships native
support; this plugin runs the Comfy-Org optimized weights (pruned int8
convrot, ~21 GB per checkpoint) and serves six video slots from the two
task checkpoints:

- FL2VA (``MiniMaxH3ImageToVideo``): ``text-gen-video`` (no image),
  ``image-gen-video`` (first frame), ``image-image-gen-video`` (first+last).
- Ref2VA (``MiniMaxH3ReferenceToVideo``): ``images-gen-video`` (<=9 images),
  ``audio-image-gen-video`` (image + voice), ``refs-gen-video``
  (omni-reference: <=9 images + <=3 videos + <=3 audio clips, <=12 files).

All six slots default to the PDD 8-step LoRA with ComfyUI's own
BlockSparseAttention (Sol-Attn selection on comfy-kitchen's CUDA kernels;
needs a cu130 torch). The FL2VA slots can opt into pi-H3 1.5 (Lakonik/pi-H3,
ComfyUI-piFlow): a 2/4-step distillation whose DWD head predicts the video
pixels at the last step, so the video VAE decode is skipped too.

The API graphs are built programmatically (not from a workflow.json): the
official t2v template wraps the pipeline in a UI subgraph, and Ref2VA needs a
variable number of loader nodes anyway. The graph mirrors the official
video_minimax_h3_* templates node-for-node (custom sampling stack with
BlockSparseAttention: RandomNoise / res_multistep / simple x20 / BasicGuider /
SamplerCustomAdvanced, then VAEDecode + VAEDecodeAudio -> CreateVideo -> SaveVideo).

Prompting: Ref2VA prompts address references as <Picture i> / <Video k> /
<Audio j> (1-based, in connection order); dialogue uses <d>[Lang] ...</d>.
H3-Context-IR (MiniMax's hosted prompt rewriter) is not open source, so
prompts are passed through verbatim; ``enhance_prompt`` is accepted and
ignored.

ComfyUI is pinned to the v0.48.0 release commit — see COMFY_COMMIT below.

Env knobs (all optional). Read when `modal deploy` runs and baked into the
image via _DEPLOY_ENV, because Modal re-imports this module in the container
where the deploy shell's environment is absent — re-deploy after changing:
  H3_GPU                   default "B200" (fastest: 10 s = 10m04 / $1.05).
                           "RTX-PRO-6000" is the budget option (Blackwell
                           96 GB, 10 s = 18m11 / $0.92 — 45% slower, 12%
                           cheaper). "H100"/"A100-80GB" only as quota
                           fallbacks — pair with H3_TEXT_ENCODER_VARIANT=int8;
                           A100 suits short clips only (15 s times out).
  H3_TEXT_ENCODER_VARIANT  "nvfp4" (default, Blackwell/B200 only) or "int8"
                           (works everywhere); must match download.py.
  H3_SHORT_EDGE            canvas short edge, default 768 (model native).
                           Lower (e.g. 512) for faster, cheaper drafts.
  H3_STEPS                 sampling steps, default 20 (official template).
  H3_TURBO                 "1" to run the three FL2VA slots on the LightX2V
                           Turbo LoRA (lightx2v/Minimax-h3-Turbo, 8-step v1.0
                           768p, Apache-2.0) instead of PDD. Opt-in alternative
                           to the PDD default; Ref2VA slots are unaffected by
                           this knob (see H3_TURBO_REF).
  H3_TURBO_STEPS           FL2VA turbo sampling steps, default 8 (the model's
                           distillation NFE; 4 is valid but softer).
  H3_TURBO_LORA            LoRA filename under loras/, default the 8-step
                           v1.0 ComfyUI export; must match download.py.
  H3_TURBO_STRENGTH        LoRA strength, default 1.0 (tuned value); shared
                           by the Ref2VA turbo LoRA.
  H3_TURBO_REF             "1" to run the Ref2VA slots (incl. the default
                           refs-gen-video) with the LightX2V Ref2VA Turbo
                           4-step v0.1 LoRA. Younger than the FL2VA one
                           (v0.1) and upstream pairs it with the FULL bf16
                           base, not our pruned int8 — A/B before enabling.
  H3_TURBO_REF_STEPS       Ref2VA turbo steps, default 4 (distill NFE).
  H3_TURBO_REF_LORA        Ref2VA LoRA filename, must match download.py.
  H3_PI                    OFF by default. "1" makes pi-H3 1.5 (DWD adapter,
                           no video VAE decode) the default for the three
                           FL2VA slots; either way a run can opt in or out
                           with the node's Advanced "pi" toggle. Cannot be
                           combined with H3_TURBO.
  H3_PI_STEPS              2 or 4 (default 4); selects the pi-H3 adapter.
  H3_PI_ATTN               attention on the pi-H3 path, default "dense": the
                           pi-H3 authors report that ComfyUI's built-in
                           (quantizing) Sol-Attn visibly degrades pi-H3. "spark"
                           / "core" trade some quality for speed — A/B with
                           bench.py before switching.
  H3_PDD                   ON by default: FL2VA and Ref2VA slots run the
                           Alibaba PAI PDD Acc
                           LoRAs at 8 NFE (measured 1.85x on Ref2VA). Set "0"
                           for the un-distilled 20-step path. Choosing
                           H3_TURBO / H3_TURBO_REF opts out of PDD instead of
                           colliding with it; setting H3_PDD=1 *and* a turbo
                           family raises at deploy time, since distillations
                           do not stack.
  H3_PDD_STEPS             PDD sampling steps, default 8 (distillation NFE).
  H3_PDD_FL2VA_LORA        PDD LoRA filenames, must match download.py.
  H3_PDD_REF2VA_LORA
  H3_SHIFT_VIDEO           override the video sigma shift. Unset, it is
  H3_SHIFT_AUDIO           derived per graph from the active LoRA: 6/3 for
                           the 768p-trained variants, 12/3 (H3 native) for
                           everything else. Only set these to try a LoRA
                           this file does not know about.
  H3_ATTN                  attention backend, default "core" (ComfyUI's own
                           BlockSparseAttention, sol-attn selection; 5 s
                           Ref2VA+PDD on B200 42 s vs 66 s on the old kijai
                           SolAttn + cu128 build). "vsa" transplants FastH3's
                           trained VSA gate (Kablex Ref2VAVSAGatePatch, needs
                           `H3_VSA=1 modal run download.py::download`);
                           "spark" runs the same node's Spark-Attn selection
                           (key-grouped blocks, closer to dense; v0.48+);
                           "dense" runs no sparse patch (quality reference).
                           Also selectable per run via the hidden `attn`
                           param — see bench.py.
  H3_VSA_SPARSITY          fraction of video key tiles VSA prunes, default
                           0.70 (upstream recommends 0.50-0.70).

Deploy:          modal deploy deploy.py
Download weights: modal run download.py::download
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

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
        "pi": {"type": "boolean", "default": False, "label": "pi-H3 fast sampling", "description": "Experimental pi-H3 1.5 distilled path (2-4 steps, prompt-sensitive). Off = PDD or full base sampling below."},
        "pi_steps": {"type": "select", "options": [4, 2], "default": 4, "label": "Steps (pi-H3)", "description": "4 is finer, 2 is about twice as fast."},
        "steps": {"type": "integer", "default": 20, "min": 4, "max": 60, "label": "Steps (base)", "description": "Used when PDD fast sampling is off."},
        "pdd_steps": {"type": "integer", "default": 8, "min": 2, "max": 16, "label": "Steps (PDD)", "description": "Used on the distilled fast path."},
        "pdd": {"type": "boolean", "default": True, "label": "PDD fast sampling", "description": "Distilled 8-step LoRA path. Off = full base sampling (slower, sometimes finer)."},
    },
    "image-gen-video": {
        "pi": {"type": "boolean", "default": False, "label": "pi-H3 fast sampling", "description": "Experimental pi-H3 1.5 distilled path (2-4 steps, prompt-sensitive). Off = PDD or full base sampling below."},
        "pi_steps": {"type": "select", "options": [4, 2], "default": 4, "label": "Steps (pi-H3)", "description": "4 is finer, 2 is about twice as fast."},
        "steps": {"type": "integer", "default": 20, "min": 4, "max": 60, "label": "Steps (base)", "description": "Used when PDD fast sampling is off."},
        "pdd_steps": {"type": "integer", "default": 8, "min": 2, "max": 16, "label": "Steps (PDD)", "description": "Used on the distilled fast path."},
        "pdd": {"type": "boolean", "default": True, "label": "PDD fast sampling", "description": "Distilled 8-step LoRA path. Off = full base sampling (slower, sometimes finer)."},
    },
    "image-image-gen-video": {
        "pi": {"type": "boolean", "default": False, "label": "pi-H3 fast sampling", "description": "Experimental pi-H3 1.5 distilled path (2-4 steps, prompt-sensitive). Off = PDD or full base sampling below."},
        "pi_steps": {"type": "select", "options": [4, 2], "default": 4, "label": "Steps (pi-H3)", "description": "4 is finer, 2 is about twice as fast."},
        "steps": {"type": "integer", "default": 20, "min": 4, "max": 60, "label": "Steps (base)", "description": "Used when PDD fast sampling is off."},
        "pdd_steps": {"type": "integer", "default": 8, "min": 2, "max": 16, "label": "Steps (PDD)", "description": "Used on the distilled fast path."},
        "pdd": {"type": "boolean", "default": True, "label": "PDD fast sampling", "description": "Distilled 8-step LoRA path. Off = full base sampling (slower, sometimes finer)."},
    },
    "images-gen-video": {
        "steps": {"type": "integer", "default": 20, "min": 4, "max": 60, "label": "Steps (base)", "description": "Used when PDD fast sampling is off."},
        "pdd_steps": {"type": "integer", "default": 8, "min": 2, "max": 16, "label": "Steps (PDD)", "description": "Used on the distilled fast path."},
        "pdd": {"type": "boolean", "default": True, "label": "PDD fast sampling", "description": "Distilled 8-step LoRA path. Off = full base sampling (slower, sometimes finer)."},
    },
    "audio-image-gen-video": {
        "steps": {"type": "integer", "default": 20, "min": 4, "max": 60, "label": "Steps (base)", "description": "Used when PDD fast sampling is off."},
        "pdd_steps": {"type": "integer", "default": 8, "min": 2, "max": 16, "label": "Steps (PDD)", "description": "Used on the distilled fast path."},
        "pdd": {"type": "boolean", "default": True, "label": "PDD fast sampling", "description": "Distilled 8-step LoRA path. Off = full base sampling (slower, sometimes finer)."},
    },
    "refs-gen-video": {
        "steps": {"type": "integer", "default": 20, "min": 4, "max": 60, "label": "Steps (base)", "description": "Used when PDD fast sampling is off."},
        "pdd_steps": {"type": "integer", "default": 8, "min": 2, "max": 16, "label": "Steps (PDD)", "description": "Used on the distilled fast path."},
        "pdd": {"type": "boolean", "default": True, "label": "PDD fast sampling", "description": "Distilled 8-step LoRA path. Off = full base sampling (slower, sometimes finer)."},
    },
}

COMFY = "/opt/ComfyUI"
# The commit tagged v0.48.0 (2026-12-09). Pinned by SHA rather than tag name
# so a moved tag cannot change the build. What this plugin relies on, by the
# release that brought it:
#   v0.35.0  #15808 H3 tokenizer special tokens (<d> dialogue markup),
#            #15908 PDD head-bank LoRAs, #16103 removes the `v = v.clone()`
#            memory workaround (the build asserts it stays gone).
#   v0.42.3  #17239 PDD head LoRAs applied to the PDD head banks.
#   >=0.45   required by ComfyUI-piFlow (pi-H3) below.
#   v0.48.0  #17988 spark-attn selection on BlockSparseAttention, #18298
#            MLP chunking (lower H3 peak VRAM), #18317 text_and_audio sinks.
COMFY_COMMIT = "96489a738aa2b10cf8505d63348543d5d9e0595a"  # v0.48.0
# Lakonik/ComfyUI-piFlow v1.4.3 (Apache-2.0, 2026-12-02): pi-H3 1.5 nodes
# (Load LakonLab Adapter, pi-Flow Scheduler, DWD Decode). Its README asks to
# remove any other pi-H3 / pi-Flow extension first; this image has none.
PIFLOW_COMMIT = "f259c78d494b16536626617104383ec0d88c0960"
# Kablex/ComfyUI-Ref2VA-VSA (Apache-2.0), 2026-09-16 tensor-lifetime fix.
REF2VA_VSA_COMMIT = "1b370329b174"
COMFY_MODELS = "/models/comfyui"
COMFY_LOG = "/tmp/comfy.log"

# Slots this plugin is the default implementation of. The other five video
# slots stay with the Seedance (bytedance) plugin.
TONGFLOW_DEFAULT_SLOTS = ["refs-gen-video"]

GPU = (os.environ.get("H3_GPU") or "B200").strip()
TE_VARIANT = (os.environ.get("H3_TEXT_ENCODER_VARIANT") or "nvfp4").strip().lower()
SHORT_EDGE = int(os.environ.get("H3_SHORT_EDGE") or 768)
STEPS = int(os.environ.get("H3_STEPS") or 20)

# FL2VA Turbo (LightX2V distill LoRA). Off by default; FL2VA slots only.
TURBO = (os.environ.get("H3_TURBO") or "").strip().lower() in ("1", "true", "on")
TURBO_STEPS = int(os.environ.get("H3_TURBO_STEPS") or 8)
TURBO_LORA = (
    os.environ.get("H3_TURBO_LORA")
    or "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
).strip()
TURBO_STRENGTH = float(os.environ.get("H3_TURBO_STRENGTH") or 1.0)
# Ref2VA Turbo (LightX2V Ref2VA 4-step v0.1, 2026-08-13). Separate knob from
# H3_TURBO: it is a generation younger (v0.1 vs v1.0) and gates our DEFAULT
# slot (refs-gen-video), so it must be opt-in on its own. Caveat: the official
# example workflow pairs this LoRA with the FULL bf16 Ref2VA base, not our
# pruned int8 — compatibility with the pruned base is untested upstream.
TURBO_REF = (
    os.environ.get("H3_TURBO_REF") or ""
).strip().lower() in ("1", "true", "on")
TURBO_REF_STEPS = int(os.environ.get("H3_TURBO_REF_STEPS") or 4)
TURBO_REF_LORA = (
    os.environ.get("H3_TURBO_REF_LORA")
    or "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
).strip()
# PDD (Parallel Decoding Distillation) acceleration LoRAs from Alibaba PAI
# (alibaba-pai/MiniMax-H3-Acc-LoRAs, 2026-08-26), 8 NFE for BOTH FL2VA and
# Ref2VA — the first 8-step option for our default refs-gen-video slot, where
# LightX2V still only ships a 4-step v0.1.
#
# These are not ordinary LoRAs: a rank-64 backbone update ships alongside a
# 32-interval bank of output heads, and each sampler step consumes the
# dt-weighted mean of the heads it spans. ComfyUI detects the bank from the
# [N*out, in] weight shape (#15908), so the stock LoraLoaderModelOnly loads
# them, but two things must hold: the sampler has to hand the model its sigma
# schedule (SamplerCustomAdvanced does), and the graph must keep H3's native
# 12/3 shifts, because the bank's interval grid was built against them.
#
# Distillations do not stack — PDD is mutually exclusive with H3_TURBO*.
# On by default: measured 1.85x on Ref2VA (226 s vs 418 s for the same seed,
# prompt and reference image on B200) with the audio track intact. Turning it
# off falls back to the un-distilled 20-step path.
_PDD_ENV = (os.environ.get("H3_PDD") or "").strip().lower()
_TURBO_CHOSEN = TURBO or TURBO_REF
if _PDD_ENV in ("0", "false", "off"):
    PDD = False
elif _PDD_ENV in ("1", "true", "on"):
    if _TURBO_CHOSEN:
        raise RuntimeError(
            "H3_PDD cannot be combined with H3_TURBO / H3_TURBO_REF: "
            "distillations do not stack. Pick one family and re-deploy."
        )
    PDD = True
else:
    # Unset: PDD is the default, but choosing a turbo family opts out of it
    # rather than colliding with it.
    PDD = not _TURBO_CHOSEN
PDD_STEPS = int(os.environ.get("H3_PDD_STEPS") or 8)
PDD_FL2VA_LORA = (
    os.environ.get("H3_PDD_FL2VA_LORA")
    or "MiniMax-H3-FL2VA-Acc-8Step_pruned_comfy.safetensors"
).strip()
PDD_REF2VA_LORA = (
    os.environ.get("H3_PDD_REF2VA_LORA")
    or "MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy.safetensors"
).strip()
# pi-H3 1.5 (Lakonik/pi-H3, MiniMax H3 community licence like the base
# weights). FL2VA only — there is no Ref2VA adapter. Not a LoRA: "Load
# LakonLab Adapter" patches the backbone and, for the DWD variants, adds a
# pixel head that predicts the frames at the last step ("DWD Decode"), so the
# video VAE never decodes. Sampling is plain Euler on the pi-Flow schedule
# (max_raw_t 1.0, final_step_size_scale 0.5 for both step counts, per the
# official 1.5 workflows) at H3's native 12/3 shifts. pi-H3 1.5 rewards long
# prompts in the official H3 format; short ones can come out worse than PDD.
_PI_ENV = (os.environ.get("H3_PI") or "").strip().lower()
if _PI_ENV in ("1", "true", "on") and TURBO:
    raise RuntimeError(
        "H3_PI cannot be combined with H3_TURBO: both claim the FL2VA slots. "
        "Pick one and re-deploy."
    )
# Off by default (2026-12-11 decision: PDD stays the default); per-run opt-in
# through the Advanced "pi" toggle works either way.
PI = _PI_ENV in ("1", "true", "on")
PI_STEPS = int(os.environ.get("H3_PI_STEPS") or 4)
if PI_STEPS not in (2, 4):
    raise ValueError(f"H3_PI_STEPS must be 2 or 4, got {PI_STEPS}")
PI_ADAPTERS = {
    2: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
    4: "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
}
PI_MAX_RAW_T = 1.0
PI_FINAL_STEP_SCALE = 0.5

# AV sigma shifts, set on the sampling model via MiniMaxH3SigmaShift like the
# official LightX2V workflows. These are a property of the active LoRA, not a
# global: the 768p variants were distilled on a shift-6 video schedule while
# H3's own default and every 544p-trained LoRA use 12. Mismatching them
# degrades motion, so derive the pair per graph and let the env force it only
# when explicitly set.
NATIVE_SHIFTS = (12.0, 3.0)
_LORA_SHIFTS = {
    "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors": (6.0, 3.0),
    "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors": (6.0, 3.0),
    "minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_bf16.safetensors": (6.0, 3.0),
    # PDD listed explicitly rather than left to the native fallback: its head
    # bank indexes the interval grid by these very shifts, so a wrong pair
    # silently blends the wrong heads instead of failing.
    PDD_FL2VA_LORA: NATIVE_SHIFTS,
    PDD_REF2VA_LORA: NATIVE_SHIFTS,
}
_SHIFT_VIDEO_ENV = os.environ.get("H3_SHIFT_VIDEO")
_SHIFT_AUDIO_ENV = os.environ.get("H3_SHIFT_AUDIO")


def _shifts(lora: Optional[str]) -> tuple[float, float]:
    """(video, audio) shift for the graph, env override winning."""
    video, audio = _LORA_SHIFTS.get(lora or "", NATIVE_SHIFTS)
    if _SHIFT_VIDEO_ENV:
        video = float(_SHIFT_VIDEO_ENV)
    if _SHIFT_AUDIO_ENV:
        audio = float(_SHIFT_AUDIO_ENV)
    return video, audio

# Attention backend between the sigma shift and the sampler. "core" keeps the
# tuning of the kijai SolAttnPatch it replaced (that node crashes the server
# on cu130 torch). ComfyUI #16382 reports artifacts from core sparse attention
# stacked on a merged turbo LoRA; our PDD A/B (2026-10-06) showed none.
ATTN_BACKENDS = ("core", "spark", "vsa", "dense")
ATTN = (os.environ.get("H3_ATTN") or "core").strip().lower()
if ATTN not in ATTN_BACKENDS:
    raise ValueError(f"H3_ATTN must be one of {ATTN_BACKENDS}, got {ATTN!r}")
PI_ATTN = (os.environ.get("H3_PI_ATTN") or "dense").strip().lower()
if PI_ATTN not in ("core", "spark", "dense"):
    raise ValueError(f"H3_PI_ATTN must be core, spark or dense, got {PI_ATTN!r}")
SPARSE_TAU = 1.5
SPARSE_WINDOW = (0.1, 0.95)
SPARSE_MIN_TOKENS = 4096
# H3 has 50 DiT blocks. Core's parser reads "-1" as block 1, so the last
# block is spelled out.
CORE_DENSE_BLOCKS = "0-2,49"
# Spark-Attn (v0.48 core): percent of key blocks each query block keeps
# exactly; the rest reach it as one weighted summary key. Node default.
SPARK_KEEP_PERCENT = 20.0
# On the 2-4 step pi-H3 path every step matters, so sparse attention covers
# the whole schedule and extra_tokens stays off — the pi-H3 1.5 workflows'
# settings (extra_tokens left block seams in pi-H3 videos, ComfyUI-piFlow
# v1.4.1 changelog).
PI_SPARSE = {"tau": 1.0, "window": (0.0, 1.0), "dense_blocks": "0,1",
             "min_tokens": 12288, "extra_tokens": 0}
VSA_GATE = "fasth3_vsa_gate.safetensors"
VSA_SPARSITY = float(os.environ.get("H3_VSA_SPARSITY") or 0.70)

FL2VA_UNET ="minimax_h3_fl2va_pruned_int8_convrot.safetensors"
REF2VA_UNET = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
TEXT_ENCODER = {
    "nvfp4": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "int8": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
}.get(TE_VARIANT, "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"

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
    modal.Image.from_registry(
        "nvidia/cuda:13.0.3-devel-ubuntu22.04", add_python="3.12"
    )
    .apt_install("git", "ffmpeg")
    # cu130 is load-bearing: on a CUDA < 13 torch, ComfyUI's quant_ops
    # disables comfy-kitchen's whole CUDA backend — its optimized int8/nvfp4
    # ops and BlockSparseAttention silently fall back to slow paths.
    .pip_install(
        "torch==2.14.1",
        "torchvision==0.29.1",
        "torchaudio==2.11.0",
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .run_commands(
        # Shallow-fetch the pinned commit (a SHA, so --branch cannot be used).
        f"git init {COMFY} && "
        f"git -C {COMFY} remote add origin "
        f"https://github.com/comfyanonymous/ComfyUI.git && "
        f"git -C {COMFY} fetch --depth 1 origin {COMFY_COMMIT} && "
        f"git -C {COMFY} checkout FETCH_HEAD",
        # Assert the `v = v.clone()` memory workaround is still gone. We used
        # to delete it here (it cost up to 4x at full resolution, #15665);
        # upstream removed it in #16103. Keeping the check turns a revert or a
        # careless pin bump into a build failure rather than a silent
        # regression that would only show up as a slow bill.
        f"! grep -q 'v = v.clone()' {COMFY}/comfy/ldm/minimax/model.py",
        f"pip install -r {COMFY}/requirements.txt",
        # Fail the build if requirements.txt swapped torch for a CUDA < 13 one.
        "python -c \"import torch; v = tuple(map(int, torch.version.cuda.split('.'))); "
        "assert v >= (13,), f'torch {torch.__version__} is CUDA {v}, need cu130+'\"",
        f"git clone https://github.com/Kablex/ComfyUI-Ref2VA-VSA.git "
        f"{COMFY}/custom_nodes/ComfyUI-Ref2VA-VSA && "
        f"git -C {COMFY}/custom_nodes/ComfyUI-Ref2VA-VSA "
        f"checkout {REF2VA_VSA_COMMIT}",
        # pi-H3 nodes. Its imports are all covered by ComfyUI's requirements.
        f"git init {COMFY}/custom_nodes/ComfyUI-piFlow && "
        f"git -C {COMFY}/custom_nodes/ComfyUI-piFlow remote add origin "
        f"https://github.com/Lakonik/ComfyUI-piFlow.git && "
        f"git -C {COMFY}/custom_nodes/ComfyUI-piFlow fetch --depth 1 origin "
        f"{PIFLOW_COMMIT} && "
        f"git -C {COMFY}/custom_nodes/ComfyUI-piFlow checkout FETCH_HEAD",
    )
    .pip_install("tongflow==1.1.1", "fastapi[standard]")
    # Modal re-imports this module inside the container, so every module-level
    # os.environ.get() above reads the *container's* environment rather than
    # the shell that ran `modal deploy`. Without baking them in, each H3_* knob
    # silently resolves to its default at runtime no matter what was exported
    # at deploy time — only H3_GPU escaped that, because @app.cls(gpu=...) is
    # evaluated locally. Keep this last so flipping a knob rebuilds one layer.
    .env({"PYTHONPATH": COMFY, "HF_HOME": "/models/hf", **_DEPLOY_ENV})
)

with image.imports():
    import json
    import subprocess
    import time
    import urllib.error
    import urllib.request


def _tail_log(n: int = 3500) -> str:
    """Last n chars of the ComfyUI server stdout (per-node execution trace),
    with download progress-bar spam stripped so the node trace stays visible."""
    try:
        with open(COMFY_LOG, "rb") as f:
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return "(no server log)"
    lines = [
        ln.strip()
        for ln in text.replace("\r", "\n").split("\n")
        if ln.strip() and "MB/s" not in ln and "B/s]" not in ln
    ]
    return "\n".join(lines)[-n:]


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
    to 32 (mirrors ComfyUI's adapt_canvas). Only the aspect ratio of the
    requested width/height is used."""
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


def _pi_accel() -> dict:
    steps = int(_adv("pi_steps", PI_STEPS))
    if steps not in PI_ADAPTERS:
        raise ValueError(f"pi_steps must be 2 or 4, got {steps}")
    return {"distill_lora": None, "distill_steps": steps,
            "pi_adapter": PI_ADAPTERS[steps]}


def _accel(fl2va: bool) -> dict:
    """Which distillation (if any) this graph runs, and at how many steps.
    pi-H3 (FL2VA only) comes first, then PDD / turbo, which are mutually
    exclusive, enforced at import. The hidden per-run ``distill`` param
    ("pi" | "pdd" | "turbo" | "base") overrides the deploy choice so bench.py
    can A/B every family on one warm container."""
    distill = _adv("distill", "")
    if distill == "pi":
        if not fl2va:
            raise ValueError("pi-H3 has no Ref2VA adapter; use pdd, turbo or base")
        return _pi_accel()
    if distill == "pdd":
        return {"distill_lora": PDD_FL2VA_LORA if fl2va else PDD_REF2VA_LORA,
                "distill_steps": PDD_STEPS}
    if distill == "turbo":
        return ({"distill_lora": TURBO_LORA, "distill_steps": TURBO_STEPS} if fl2va
                else {"distill_lora": TURBO_REF_LORA, "distill_steps": TURBO_REF_STEPS})
    if distill == "base":
        return {"distill_lora": None, "distill_steps": 0}
    if distill:
        raise ValueError(f"distill must be pi, pdd, turbo or base, got {distill!r}")
    if fl2va and _adv("pi", PI):
        return _pi_accel()
    if PDD and _adv("pdd", True):
        return {"distill_lora": PDD_FL2VA_LORA if fl2va else PDD_REF2VA_LORA,
                "distill_steps": PDD_STEPS}
    if fl2va and TURBO:
        return {"distill_lora": TURBO_LORA, "distill_steps": TURBO_STEPS}
    if not fl2va and TURBO_REF:
        return {"distill_lora": TURBO_REF_LORA, "distill_steps": TURBO_REF_STEPS}
    return {"distill_lora": None, "distill_steps": 0}


def _attention_node(wf: dict, model_src: str, pi: bool = False) -> str:
    """Add the run's attention backend (node "50") after ``model_src`` and
    return the node the sampler should read the model from. The pi-H3 path
    has its own default (dense) and sparse settings (PI_SPARSE)."""
    attn = str(_adv("attn", PI_ATTN if pi else ATTN)).strip().lower()
    if attn in ("core", "spark"):
        inputs: dict[str, Any] = {"model": [model_src, 0]}
        # DynamicCombo: the option key, then its inputs dot-prefixed.
        if attn == "core":
            inputs["selection"] = "sol-attn"
            inputs["selection.tau"] = PI_SPARSE["tau"] if pi else SPARSE_TAU
        else:
            inputs["selection"] = "spark-attn"
            inputs["selection.keep_percent"] = SPARK_KEEP_PERCENT
        window = PI_SPARSE["window"] if pi else SPARSE_WINDOW
        inputs.update({
            "start_percent": window[0],
            "end_percent": window[1],
            "dense_blocks": PI_SPARSE["dense_blocks"] if pi else CORE_DENSE_BLOCKS,
            "min_tokens": PI_SPARSE["min_tokens"] if pi else SPARSE_MIN_TOKENS,
            "extra_tokens": PI_SPARSE["extra_tokens"] if pi else 256,
            "sink_conditioning": "exact_kv_and_rows",
            "verbose": False,
        })
        wf["50"] = {"class_type": "BlockSparseAttention", "inputs": inputs}
    elif attn == "vsa":
        if pi:
            raise ValueError("attn=vsa is a Ref2VA gate; use core, spark or dense with pi-H3")
        # Brings its own attention override and refuses to stack on another,
        # so it replaces the core sparse patch rather than following it.
        wf["50"] = {
            "class_type": "Ref2VAVSAGatePatch",
            "inputs": {
                "model": [model_src, 0],
                "gate_file": VSA_GATE,
                "sparsity": _adv("vsa_sparsity", VSA_SPARSITY),
            },
        }
    elif attn == "dense":
        return model_src
    else:
        raise ValueError(f"attn must be one of {ATTN_BACKENDS}, got {attn!r}")
    return "50"


def _sampling_stack(wf: dict, cond_node: str, latent_node_slot: tuple, seed: int,
                    distill_lora: Optional[str] = None, distill_steps: int = 0,
                    pi_adapter: Optional[str] = None) -> None:
    """Shared tail of both graphs: loaders are added by the callers; this wires
    the official template's custom sampling stack + AV decode + mp4 mux.
    The attention backend (core sparse by default) is picked by _attention_node.

    With ``distill_lora`` set: the distill LoRA (PDD or LightX2V turbo) is
    applied right after the UNet loader and sampling drops to
    ``distill_steps`` plain Euler on the
    ``simple`` schedule — the uniform-grid contract the LoRAs were distilled
    on. Model chain mirrors the official LightX2V workflows:
    UNETLoader -> [LoraLoaderModelOnly] -> MiniMaxH3SigmaShift -> [attention].

    With ``pi_adapter`` set (pi-H3 1.5, mirroring its official DWD workflow):
    UNETLoader -> Load LakonLab Adapter -> MiniMaxH3SigmaShift (12/3) ->
    [attention], sampled with Euler on the pi-Flow schedule for
    ``distill_steps`` steps, and the frames come from DWD Decode instead of
    the video VAE. Audio still goes through the audio VAE."""
    model_src = "1"
    if pi_adapter:
        wf["49"] = {
            "class_type": "Load LakonLab Adapter",
            "inputs": {"model": ["1", 0], "adapter_name": pi_adapter,
                       "adapter_strength": 1.0},
        }
        model_src = "49"
    elif distill_lora:
        wf["49"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": distill_lora,
                "strength_model": TURBO_STRENGTH,
            },
        }
        model_src = "49"
    shift_video, shift_audio = _shifts(distill_lora)
    wf["51"] = {
        "class_type": "MiniMaxH3SigmaShift",
        "inputs": {"model": [model_src, 0],
                   "shift_video": shift_video, "shift_audio": shift_audio},
    }
    model_src = _attention_node(wf, "51", pi=bool(pi_adapter))
    wf["6"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    wf["7"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "euler" if (distill_lora or pi_adapter)
                   else "res_multistep"},
    }
    if pi_adapter:
        wf["8"] = {
            "class_type": "pi-Flow Scheduler",
            "inputs": {"model": [model_src, 0], "steps": distill_steps,
                       "min_raw_t": 0.0, "max_raw_t": PI_MAX_RAW_T,
                       "final_step_size_scale": PI_FINAL_STEP_SCALE},
        }
    else:
        wf["8"] = {
            "class_type": "BasicScheduler",
            "inputs": {"model": [model_src, 0], "scheduler": "simple",
                       "steps": _adv("pdd_steps", distill_steps) if distill_lora else _adv("steps", STEPS),
                       "denoise": 1.0},
        }
    wf["9"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": [model_src, 0], "conditioning": [cond_node, 0]},
    }
    wf["12"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["6", 0],
            "guider": ["9", 0],
            "sampler": ["7", 0],
            "sigmas": ["8", 0],
            "latent_image": list(latent_node_slot),
        },
    }
    wf["13"] = (
        {"class_type": "DWD Decode", "inputs": {"samples": ["12", 0]}}
        if pi_adapter else
        {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["3", 0]}}
    )
    wf["14"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["12", 0], "vae": ["4", 0]}}
    wf["15"] = {
        "class_type": "CreateVideo",
        "inputs": {"images": ["13", 0], "fps": float(FPS), "audio": ["14", 0]},
    }
    wf["16"] = {
        "class_type": "SaveVideo",
        "inputs": {"video": ["15", 0], "filename_prefix": "video/TongFlow_H3",
                   "format": "auto", "codec": "auto"},
    }


def _base_loaders(wf: dict, unet: str) -> None:
    wf["1"] = {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}}
    wf["2"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "minimax"}}
    wf["3"] = {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}}
    wf["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}}


def _fl2va_graph(prompt: str, width: int, height: int, frames: int, seed: int,
                 first_frame: Optional[str], last_frame: Optional[str]) -> dict:
    """t2va / first-frame / first+last-frame via MiniMaxH3ImageToVideo."""
    wf: dict[str, Any] = {}
    _base_loaders(wf, FL2VA_UNET)
    cond_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": frames,
    }
    if first_frame:
        wf["10"] = {"class_type": "LoadImage", "inputs": {"image": first_frame}}
        cond_inputs["first_frame"] = ["10", 0]
    if last_frame:
        wf["11"] = {"class_type": "LoadImage", "inputs": {"image": last_frame}}
        cond_inputs["last_frame"] = ["11", 0]
    wf["5"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": cond_inputs}
    _sampling_stack(wf, "5", ("5", 1), seed, **_accel(fl2va=True))
    return wf


def _ref2va_graph(prompt: str, width: int, height: int, frames: int, seed: int,
                  image_files: list[str], video_files: list[tuple[str, bool]],
                  audio_files: list[str]) -> dict:
    """Omni-reference via MiniMaxH3ReferenceToVideo. ``video_files`` entries are
    (filename, has_audio_track); a video's own soundtrack is wired as its
    paired ref_video_audio so H3 sees the clip with its sound."""
    wf: dict[str, Any] = {}
    _base_loaders(wf, REF2VA_UNET)
    cond_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "audio_vae": ["4", 0],
        "prompt": prompt,
        "width": width,
        "height": height,
        "length": frames,
        "ref_image_size": "match",
    }
    for i, fn in enumerate(image_files):
        nid = str(100 + i)
        wf[nid] = {"class_type": "LoadImage", "inputs": {"image": fn}}
        cond_inputs[f"ref_images.ref_image_{i}"] = [nid, 0]
    for i, (fn, has_audio) in enumerate(video_files):
        load_id, comp_id = str(110 + i), str(115 + i)
        wf[load_id] = {"class_type": "LoadVideo", "inputs": {"file": fn}}
        wf[comp_id] = {"class_type": "GetVideoComponents", "inputs": {"video": [load_id, 0]}}
        cond_inputs[f"ref_videos.ref_video_{i}"] = [comp_id, 0]
        if has_audio:
            cond_inputs[f"ref_video_audios.ref_video_audio_{i}"] = [comp_id, 1]
    for i, fn in enumerate(audio_files):
        nid = str(120 + i)
        wf[nid] = {"class_type": "LoadAudio", "inputs": {"audio": fn}}
        cond_inputs[f"ref_audios.ref_audio_{i}"] = [nid, 0]
    wf["5"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond_inputs}
    _sampling_stack(wf, "5", ("5", 1), seed, **_accel(fl2va=False))
    return wf


def _submit_graph(base, wf):
    """Submit an API workflow, poll, return (True, mp4_bytes) or (False, error).

    Prints [h3-timing] phase lines to the container stdout (visible in Modal
    logs, unlike the ComfyUI subprocess log): queue->done wall clock, plus the
    sampling-only span parsed from history execution messages when present."""
    t0 = time.monotonic()
    body = json.dumps({"prompt": wf}).encode()
    req = urllib.request.Request(
        f"{base}/prompt", data=body, headers={"Content-Type": "application/json"}
    )
    try:
        pid = json.loads(urllib.request.urlopen(req, timeout=30).read())["prompt_id"]
    except urllib.error.HTTPError as e:
        return False, f"workflow rejected: {e.read().decode()[:1500]}"
    except (urllib.error.URLError, ConnectionError) as e:
        return False, f"ComfyUI server lost: {e}\n[server log]\n" + _tail_log()
    out = None
    final_status = {}
    for _ in range(3600):
        time.sleep(1)
        try:
            with urllib.request.urlopen(f"{base}/history/{pid}", timeout=10) as r:
                hist = json.loads(r.read())
        except (urllib.error.URLError, ConnectionError) as e:
            # The server process died mid-graph (segfault, OOM kill): the
            # log tail is the only record of why.
            print(f"[h3-timing] server lost after {time.monotonic() - t0:.0f}s",
                  flush=True)
            return False, f"ComfyUI server lost: {e}\n[server log]\n" + _tail_log()
        if pid not in hist:
            continue
        h = hist[pid]
        status = h.get("status", {})
        final_status = status
        if status.get("status_str") == "error":
            print(f"[h3-timing] graph FAILED after {time.monotonic() - t0:.0f}s",
                  flush=True)
            return False, (
                "comfy error: " + json.dumps(status.get("messages", status))[:1500]
                + "\n[server log]\n" + _tail_log()
            )
        if h.get("outputs") and status.get("completed"):
            out = h["outputs"]
            break
    if not out:
        print(f"[h3-timing] graph TIMED OUT after {time.monotonic() - t0:.0f}s",
              flush=True)
        return False, "timed out\n[server log]\n" + _tail_log()
    # execution_start/_success carry ms timestamps -> pure execution span
    # (excludes our polling latency; on first run it includes model load).
    exec_s = None
    try:
        stamps = {m[0]: m[1].get("timestamp") for m in final_status.get("messages", [])
                  if isinstance(m, (list, tuple)) and len(m) > 1 and isinstance(m[1], dict)}
        if stamps.get("execution_start") and stamps.get("execution_success"):
            exec_s = (stamps["execution_success"] - stamps["execution_start"]) / 1000.0
    except Exception:
        pass
    print(f"[h3-timing] graph done: wall={time.monotonic() - t0:.0f}s"
          + (f" exec={exec_s:.0f}s" if exec_s else ""), flush=True)
    for node_out in out.values():
        for key in ("gifs", "videos", "images"):
            for item in node_out.get(key, []):
                fn, sub = item.get("filename"), item.get("subfolder", "")
                typ = item.get("type", "output")
                d = {"output": "output", "temp": "temp"}.get(typ, "output")
                path = os.path.join(COMFY, d, sub, fn or "")
                if fn and fn.endswith((".mp4", ".webm")) and os.path.isfile(path):
                    with open(path, "rb") as fh:
                        raw = fh.read()
                    if raw:
                        return True, raw
    summary = {}
    for nid, node_out in out.items():
        keys = {k: node_out.get(k) for k in ("gifs", "videos", "images") if node_out.get(k)}
        if keys:
            summary[nid] = keys
    return False, (
        "no video output; outputs=" + json.dumps(summary)[:600]
        + "; messages=" + json.dumps(final_status.get("messages", final_status))[:600]
        + "\n[server log]\n" + _tail_log()
    )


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
        """Boot the ComfyUI server once; reused across calls (models stay warm)."""
        t0 = time.monotonic()
        os.makedirs(COMFY_MODELS, exist_ok=True)
        with open(os.path.join(COMFY, "extra_model_paths.yaml"), "w") as f:
            f.write(
                "h3_volume:\n"
                f"  base_path: {COMFY_MODELS}/\n"
                "  diffusion_models: diffusion_models\n"
                "  vae: vae\n"
                "  text_encoders: text_encoders\n"
                "  loras: loras\n"
            )
        for flag, on, lora in (("H3_TURBO", TURBO, TURBO_LORA),
                               ("H3_TURBO_REF", TURBO_REF, TURBO_REF_LORA),
                               ("H3_PDD", PDD, PDD_FL2VA_LORA),
                               ("H3_PDD", PDD, PDD_REF2VA_LORA),
                               ("H3_PI", PI, PI_ADAPTERS[2]),
                               ("H3_PI", PI, PI_ADAPTERS[4])):
            if on and not os.path.isfile(
                os.path.join(COMFY_MODELS, "loras", lora)
            ):
                raise RuntimeError(
                    f"{flag}=1 but loras/{lora} is missing from the models "
                    "volume — run `modal run download.py::download` first"
                )
        if ATTN == "vsa" and not os.path.isfile(
            os.path.join(COMFY_MODELS, "loras", VSA_GATE)
        ):
            raise RuntimeError(
                f"H3_ATTN=vsa but loras/{VSA_GATE} is missing from the models "
                "volume — run `H3_VSA=1 modal run download.py::download` first"
            )
        self._logfh = open(COMFY_LOG, "wb")
        self.proc = subprocess.Popen(
            [
                "python",
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                "8188",
                "--disable-auto-launch",
            ],
            cwd=COMFY,
            stdout=self._logfh,
            stderr=subprocess.STDOUT,
        )
        self.base = "http://127.0.0.1:8188"
        info = None
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError(f"ComfyUI exited early: {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.base}/object_info", timeout=2) as r:
                    if r.status == 200:
                        info = json.loads(r.read())
                        break
            except Exception:
                time.sleep(1)
        if info is None:
            raise RuntimeError("ComfyUI server did not become ready")
        # Fail fast if this ComfyUI build predates the H3 nodes.
        for cls in ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"):
            if cls not in info:
                raise RuntimeError(
                    f"{cls} missing from ComfyUI {COMFY_COMMIT[:12]} — bump COMFY_COMMIT"
                )
        # ComfyUI only logs a custom node that fails to import; with pi-H3 on,
        # that would surface as a rejected graph on the first FL2VA request.
        if PI:
            for cls in ("Load LakonLab Adapter", "pi-Flow Scheduler", "DWD Decode"):
                if cls not in info:
                    raise RuntimeError(
                        f"{cls} missing: ComfyUI-piFlow {PIFLOW_COMMIT[:12]} did not "
                        "load — see the ComfyUI log\n" + _tail_log()
                    )
        print(
            f"[h3-timing] comfy {COMFY_COMMIT[:12]} ready in "
            f"{time.monotonic() - t0:.0f}s "
            f"(gpu={GPU} te={TE_VARIANT} steps={STEPS} "
            f"shift=fl2va{_shifts(TURBO_LORA if TURBO else None)[0]:g}"
            f"/ref2va{_shifts(TURBO_REF_LORA if TURBO_REF else None)[0]:g} turbo="
            + (f"on/{TURBO_STEPS}step" if TURBO else "off")
            + " turbo_ref="
            + (f"on/{TURBO_REF_STEPS}step" if TURBO_REF else "off")
            + f" pdd={'on/' + str(PDD_STEPS) + 'step' if PDD else 'off'}"
            + f" pi={'on/' + str(PI_STEPS) + 'step/' + PI_ATTN if PI else 'off'}"
            + f" attn={ATTN}"
            + ") — weights load lazily on the first graph",
            flush=True,
        )

    @modal.exit()
    def _shutdown(self) -> None:
        try:
            self.proc.terminate()
        except Exception:
            pass

    # ── input staging ──────────────────────────────────────────────────

    def _write_input(self, name: str, data: bytes) -> str:
        os.makedirs(f"{COMFY}/input", exist_ok=True)
        with open(f"{COMFY}/input/{name}", "wb") as f:
            f.write(data)
        return name

    def _has_audio_stream(self, name: str) -> bool:
        try:
            res = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a",
                 "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                 f"{COMFY}/input/{name}"],
                capture_output=True, text=True, timeout=30,
            )
            return "audio" in (res.stdout or "")
        except Exception:
            return False

    def _media_duration(self, name: str) -> float:
        try:
            res = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "csv=p=0", f"{COMFY}/input/{name}"],
                capture_output=True, text=True, timeout=30,
            )
            return float((res.stdout or "0").strip())
        except Exception:
            return 0.0

    def _stage_audio(self, idx: int, aud) -> str:
        ext = _AUDIO_EXT.get((getattr(aud, "mime", None) or "").lower(), "mp3")
        return self._write_input(f"ref_aud_{idx}.{ext}", prompt_media_to_bytes(aud))

    # ── shared slot bodies ─────────────────────────────────────────────

    def _fl2va(self, text, width, height, duration, seed,
               first: Optional[bytes], last: Optional[bytes]):
        w, h = _canvas(width, height)
        frames = _frames_from_duration(duration)
        a = _accel(fl2va=True)
        pi = a.get("pi_adapter")
        print(f"[h3-timing] request fl2va {w}x{h} {frames}f "
              f"steps={a['distill_steps'] or STEPS} "
              f"{'pi=' + pi if pi else 'lora=' + (a['distill_lora'] or 'none')} "
              f"attn={_adv('attn', PI_ATTN if pi else ATTN)}",
              flush=True)
        first_fn = self._write_input("first.png", first) if first else None
        last_fn = self._write_input("last.png", last) if last else None
        wf = _fl2va_graph((text or "").strip(), w, h, frames, _seed(seed),
                          first_fn, last_fn)
        return _submit_graph(self.base, wf)

    def _ref2va(self, text, width, height, frames, seed,
                images: list[bytes], videos: list[bytes], audios: list) -> tuple:
        w, h = _canvas(width, height)
        a = _accel(fl2va=False)
        print(f"[h3-timing] request ref2va {w}x{h} {frames}f "
              f"steps={a['distill_steps'] or STEPS} "
              f"lora={a['distill_lora'] or 'none'} attn={_adv('attn', ATTN)} "
              f"refs={len(images)}i/{len(videos)}v/{len(audios)}a", flush=True)
        image_files = [
            self._write_input(f"ref_img_{i}.png", b) for i, b in enumerate(images)
        ]
        video_files = []
        for i, b in enumerate(videos):
            fn = self._write_input(f"ref_vid_{i}.mp4", b)
            video_files.append((fn, self._has_audio_stream(fn)))
        audio_files = [self._stage_audio(i, a) for i, a in enumerate(audios)]
        wf = _ref2va_graph((text or "").strip(), w, h, frames, _seed(seed),
                           image_files, video_files, audio_files)
        return _submit_graph(self.base, wf)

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
        aud_fn = self._stage_audio(0, input.audio)
        frames = _frames_from_duration(self._media_duration(aud_fn))
        text = (input.text or "").strip() or (
            "The character in <Picture 1> speaks with the voice from <Audio 1>."
        )
        w, h = _canvas(input.width, input.height)
        img_fn = self._write_input("ref_img_0.png", img)
        print(f"[h3-timing] request ref2va(audio-image) {w}x{h} {frames}f "
              f"steps={_accel(fl2va=False)['distill_steps'] or STEPS}", flush=True)
        wf = _ref2va_graph(text, w, h, frames, 42, [img_fn], [], [aud_fn])
        ok, res = _submit_graph(self.base, wf)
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
