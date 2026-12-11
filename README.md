# tongflow-modal-minimax-h3

Self-hosted [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) for
[TongFlow](https://github.com/tong-io/tongflow): 33B omni-modal video
generation with **native stereo audio** (24 fps, 768 short edge, ~5–15 s),
run with [tela](https://github.com/sfumato-ai/tela) — a C++20/CUDA inference
engine for the H3 family — on [Modal](https://modal.com), using the
[Comfy-Org optimized weights](https://huggingface.co/Comfy-Org/MiniMax-H3)
(pruned int8 ConvRot).

Runs entirely inside **your own** Modal account, on an **RTX PRO 6000**
(Blackwell, 96 GB). See [When to use this plugin](#when-to-use-this-plugin)
before adopting it — for plain speed, fal's hosted H3 Max wins outright.

## Slots

| Slot | H3 mode | Inputs | Fast sampling |
|---|---|---|---|
| `text-gen-video` | FL2VA t2va | text | Turbo 8-step |
| `image-gen-video` | FL2VA first frame | text + image | Turbo 8-step |
| `image-image-gen-video` | FL2VA first+last frame | text + 2 images | Turbo 8-step |
| `images-gen-video` | Ref2VA | text + ≤9 reference images | Pika 6-step |
| `audio-image-gen-video` | Ref2VA | image + audio (duration follows the audio) | Pika 6-step |
| `refs-gen-video` **(default)** | Ref2VA omni-reference | text + ≤9 images + ≤3 videos + ≤3 audio clips (≤12 files; audio never alone) | Pika 6-step |

Output is always a single `video/mp4` with the stereo track muxed in.

The node's **Advanced** section has three controls per slot: **Fast
sampling** (on; off = the 25-step base schedule), **Steps (base)** (25) and
**Sparse attention** (tela's Spark, on; off = dense).

**Prompting Ref2VA:** address references as `<Picture 1>`, `<Video 1>`,
`<Audio 1>` (1-based, in connection order: images, then videos, then audio).
A reference video's own soundtrack also enters as an `<Audio>` reference.
MiniMax's hosted prompt rewriter (H3-Context-IR) is not open source, so prompts
pass through verbatim; `enhance_prompt` is accepted and ignored. Ref2VA works
best with H3's six-section prompt (`subject_definitions`, `summary`,
`retention_analysis`, `detailed_description`, `overall_soundscape`,
`non_diegetic_music`) — short one-liners tend to copy `<Video 1>` unchanged.
See tela's [MiniMax-H3 prompting guide](https://github.com/sfumato-ai/tela/blob/main/skills/tela/models/minimax-h3.md).

**Prompting FL2VA:** the first / last frame are unlabeled keyframes — do not
write `<Picture 1>` for them. One to three sentences on the camera move, the
motion that bridges the frames and the ambient sound work best.

Dialogue is written as `<d>[English] Line of dialogue.</d>` with a stable
speaker ID, e.g. `<Subject 1> (S1) says: <d>[English] ...</d>`; budget about
2–3 spoken words per second.

## Constraints

- Duration is clamped to the trained range **~5.2–15.1 s** (frame grid `17k+5`
  at 24 fps: 124–362 frames). Out-of-range values are clamped, so a 3 s
  request produces ~5.2 s and 30 s produces ~15.1 s.
- Output canvas: short edge 768 (model native), dimensions ×32, area-capped at
  768×1344. Only the aspect ratio of the requested width×height is used.
- 768p only — H3-Regenerate-2K (the official 2K refiner) is not open source.
- tela runs on RTX 30/40/50 and RTX PRO 6000 class GPUs (`sm_86` / `sm_89` /
  `sm_120`) only. A100, H100 and B200 are not supported, so the GPU is fixed.

## License

**tela is [BUSL-1.1](https://github.com/sfumato-ai/tela/blob/main/LICENSE)**,
not open source. Production use is free for individuals and for companies
whose revenue *and* funding are each under USD 1M. Running it in production
on behalf of a third party at or above USD 1M, or offering it as a
general-purpose hosted inference API, needs a commercial licence from Sfumato
AI. The model weights keep their own licences (MiniMax H3 community licence
for H3 and the Pika LoRA, Apache-2.0 for the LightX2V Turbo LoRA).

## Files

Weights land on the shared `models` Modal volume under `/models/comfyui/`,
which tela reads as its `--models` root:

| File | Size |
|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 21.0 GB |
| `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 21.0 GB |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.7 GB |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | int8 decoder + full encoder |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 0.6 GB |
| `loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` | 2.0 GB |
| `loras/pika_h3_flex_ref2va_v1_bf16.safetensors` (Pika H3 Flex ComfyUI export) | 2.0 GB |

The tela binary (pinned release + SHA-256) is baked into the image.

## How it runs

Each request runs one `tela render` process in the container (nothing is kept
warm: the container scales down 2 s after the last call). The command follows
tela's documented recipes:

- Ref2VA: `--checkpoint minimax_h3_ref2va_pruned_int8_convrot`, Pika LoRA
  folded (`:fold`), `--sampler lcm` on the Pika knots, `--spark on`.
- FL2VA: `--checkpoint minimax_h3_fl2va_pruned_int8_convrot`, LightX2V Turbo
  8-step 768p LoRA folded, `--sampler euler --shift 6/3` on the turbo knots,
  `--spark on`, keyframes via `--first-frame` / `--last-frame`.
- Base (fast off): `--lora none --sampler euler --steps 25 --shift 6/3`.
- Always `--quant dit=int8 --quant vae-video-dec=int8 --cfg 1.0 --audio
  generate`; the text encoder resolves to NVFP4-AWQ on Blackwell.

### When to use this plugin

Self-hosting H3 is **not the fast way to generate video**. fal serves *H3 Max*
— their post-trained H3 — through the
[fal router plugin](https://github.com/tong-io/tongflow-router-fal), returning
a 5 s 768p clip in seconds, from a model that scores better than stock H3.

Reach for self-hosting when one of these is the point:

- **Data residency** — inputs and outputs never leave your own Modal account.
- **No third-party content filter** — hosted APIs such as Seedance reject
  reference images that may show a real person.
- **No third-party dependency** — no per-account rate limits, no vendor
  deprecating an endpoint out from under a saved workflow.
- **The full Ref2VA surface** — `refs-gen-video` mixes up to 9 images, 3 videos
  and 3 audio clips in one context.

## Test runbook (run these yourself — every step below bills Modal)

Use a venv with `modal` and `tongflow==1.1.1` (PyPI), from this plugin
directory.

### 1. Download weights (CPU-only, one-off)

```bash
modal run download.py::download
modal volume ls models comfyui/vae
modal volume ls models comfyui/loras
```

Re-running skips existing files; a mid-download failure resumes where it
stopped (per-file commits).

### 2. Deploy + boot check

```bash
modal deploy deploy.py
```

Then trigger any generation and watch `modal app logs
tongflow-modal-minimax-h3`. Boot checks that every required file is on the
volume and logs `tela doctor` (GPU arch, VRAM, model roots, ffmpeg). Each
request logs the tela exit code, wall time and the tail of its output under
`[h3-timing]`.

### 3. One clip per slot

- **Text → video**, 5 s, 16:9: confirm the mp4 has **real** audio:

  ```bash
  ffprobe out.mp4                                 # 1 video + 1 stereo audio stream
  ffmpeg -i out.mp4 -af volumedetect -f null -    # mean_volume must not be -inf
  ```

- **I2V** and **first+last frame**: check both endpoints are honored.
- **Images → video**: 2–3 reference images, prompt with `<Picture n>` tags.
- **Audio + image**: portrait + a short speech clip; duration follows the
  audio.
- **Omni-reference** (`refs-gen-video`): e.g. 2 images + 1 video + 1 audio.
- One 15 s run to check headroom at max length.

### 4. A/B sampling and attention (`bench.py`)

`bench.py` runs a matrix of `<sampling>/<attention>` (`fast` | `base`,
`spark` | `dense`) on one deploy, same seed, through the per-run params, in
its own container pool (1 container, 30 s scaledown).

```bash
python bench.py --image ref.png --prompt "<Picture 1> ..."          # shows the plan
python bench.py --image ref.png --prompt "<Picture 1> ..." --yes    # bills Modal
python bench.py --slot t2v --prompt "..." --yes                     # FL2VA
```

Default matrix: `fast/spark` (cold warm-up, seed+1), `fast/spark`,
`fast/dense`, `base/spark`. Check each clip by eye, not just the timing.

### 5. Applying env changes

`H3_SHORT_EDGE` (768) and `H3_STEPS` (25) are read when `modal deploy` runs
and baked into the image. `entry.py` re-deploys only when `deploy.py`'s
content hash changes; after changing them in Settings, clear the cache entry
(`rm ~/.tongflow/modal-cache/tongflow-modal-minimax-h3.json`) or run
`modal deploy deploy.py` with the new env exported.

## History

Up to commit `c5e3e7d` this plugin ran headless ComfyUI (v0.48.0) on a B200
with the Alibaba PAI PDD 8-step LoRAs and ComfyUI's block-sparse attention;
that build is in the git history.
