# Hardware: what was measured, what is supported

Every row below is a Deep Dream (or a trainer run) measured on a rented
Linux machine. Nothing here is estimated. "Not measured" means no run
recorded it. Training on Apple Silicon is tested end to end (see the
README), but no Mac run measured these numbers, so it has no row.

## How Songe fits a model on the card

What `main` does (`src/songe/backends/torch.py`, `memory.py`,
`sleep/sizing.py`):

- **bf16 base** when the weights (2 bytes per parameter) fit the free memory
  times `memory_fraction`.
- **4-bit base** (bitsandbytes nf4) when they do not. This works on CUDA
  only. When the base is 4-bit, activations are saved to host RAM and the
  optimizer is a paged 8-bit AdamW (`offload_activations` and `optimizer`
  both default to `auto`).
- **Stored-quantized checkpoints** (FP8, NVFP4) load as they are, with no
  4-bit on top. FP8 needs the `kernels` package and NVFP4 builds need
  `compressed-tensors`; Songe checks for them before a Dream (#277).
- **Packed experts** (Inkling 2 Mini, Qwen3.8-Flash-Next): the experts stay
  packed and frozen, and LoRA trains the other layers. Flash-Next keeps its
  experts in host RAM.
- **Calibration and slices.** Before training, Songe measures the longest
  sample that fits, then trains in slices it can resume. A live memory guard
  pauses work when the card or host RAM runs short.
- **GGUF.** Songe trains on the weights the GGUF was made from. If
  transformers cannot read that GGUF, `songe models MODEL download` fetches
  the original repository the file names (#274).

## Measured runs

Columns:

- **Settings**: `main` means `main`'s default Deep Dream settings at the time
  (rank 64, learning rate 5e-6, at most 72 samples, one pass; since config
  schema 7 the defaults are 6e-5, 4 passes, a 512-token answer window, so a
  Dream trains about 4x as many samples). Other rows used a PR's recipe and
  train far longer.
- **Peak**: Songe's own training peak where it was recorded, otherwise the
  whole card as nvidia-smi reports it, model server included.
- **Dream time**: from the press to the verdict.

| Card | Model as served | What Songe trained on, how | Peak | Training / Dream time | Result | Settings |
| --- | --- | --- | --- | --- | --- | --- |
| RTX PRO 6000 Blackwell 96 GB | Qwen3.8-27B-FP8 (official), vLLM 0.34.0 at 0.40 of the card | the FP8 weights, LoRA through FP8 layers | 41.0 GB training; card up to 79,678 MiB | 2,021 s (20 steps) / 2 h 14 min (practice was reused, not timed) | fits; refused (24 ties), #258 | `main` c22031e |
| RTX PRO 6000 Blackwell 96 GB | Inkling 2 Mini (official NVFP4), vLLM nightly | packed experts; LoRA on the attention projections vLLM serves | not measured | 566 s (7 steps) / 2 h 13 min | fits; refused (24 ties) | `main` + #239 #240 #246 (all merged since) |
| L40S 46 GB, 1.5 TB RAM | Qwen3.8-27B unsloth UD-Q4_K_M GGUF, llama.cpp | the original `Qwen/Qwen3.8-27B` weights (#274); trained in slices | card 44,012 MiB (llama-server about 17,849 MiB of it) | 1,544 s (20 steps) / 185 min (practice 90, measuring 8, check 58) | fits; refused (better on 3 of 24, drift 0.015) | `main` 3691b7d + #237 #244 #274 (merged since) |
| L40S 46 GB, 188 GB RAM | same GGUF | the GGUF dequantized in host RAM (path before #274) | 18,258 MiB card | not measured | stopped: memory guard at critical host pressure while converting | PR stack |
| RTX 5090 32 GB, 117 GB RAM | Qwen3.8-Flash-Next UD-Q2_K_XL GGUF, llama.cpp `--cpu-moe` | the official FP8 checkpoint; experts packed to 4 bits in pinned host RAM, n-gram table memory-mapped | 13.5 GB training, card 14.3 GB; host 73.9 GB at calibration | 620 s (4 steps) / 3 h 54 min (14,069 s, calibration included) | fits; refused. The user's llama-server had to be stopped: 117 GB RAM cannot hold both | #289 (merged since) |
| RTX 5090 32 GB | Inkling 2 Mini (official NVFP4), vLLM at 0.85 (26.3 GB held) | packed experts | not measured | none | out of memory at calibration beside the server (#135; since #142 the status says to stop the server or use a second card) | `main` 9a7605a |
| RTX 5090 32 GB | same, vLLM stopped by hand | packed experts | 21.6 GB device | one 256-token step 371 s; calibration unfinished after 20 min | stopped: not practical (scenes carry about 8,300 to 9,700 tokens of agent prompt) | `main` 9a7605a |
| RTX 5090 32 GB | Inkling 2 Mini unsloth UD-Q4_K_M GGUF, llama.cpp | nothing | none | none | cannot train: transformers cannot read the `inkling2_loop` GGUF, and the file names no original repository (#278 says so in the Dream note) | PR stack |
| RTX 5090 32 GB (trainer only, no model server) | Qwen3.8-27B | bf16 weights loaded in 4 bits (nf4), activation offload | 17.0 GB (15.6 GB loaded) | 96 steps in 3,395 s | fits | `main` 3691b7d |
| H200 143 GB | Qwen3.8-27B bf16, vLLM 0.34.0 at 0.42 | bf16 | card 117,012 MiB | 9,183 s (569 steps) / 16,051 s | fits; adopted | rank 16, lr 1e-4, 512 samples (#169-style), not `main` |
| RTX PRO 6000 Blackwell 96 GB | Qwen3.8-27B-FP8, vLLM | the FP8 weights | card about 70 GB, server included (first try of the run) | 4,699 s (248 steps) / 2 h 42 min | fits; refused | #285 (draft), not `main` |

Gradient window on a 32 GB card, trainer only (Qwen3.8-27B in 4 bits, `main`
3691b7d). One sample is the window plus 256 tokens, so the window is full.
The 24 GB row is a 32 GB card capped with `memory_fraction = 0.735`, not a
real 24 GB card:

| Card | 2k | 4k | 8k | 12k | 16k |
| --- | --- | --- | --- | --- | --- |
| 32 GB | 18.5 GB | 20.3 GB | 24.5 GB | 28.7 GB | out of memory |
| 24 GB (capped) | 18.6 GB | 20.5 GB | out of memory | out of memory | out of memory |

Not measured yet: a full Deep Dream of Qwen3.8-27B in 4 bits on one RTX
5090 with the user's model server beside it, and any Deep Dream on a 24 GB
or 16 GB card (RTX 4090, 3090, 4080).

## Support matrix

**tested**: a recorded run on that setup. **untested**: the code has a path
for it, but no run is recorded. **unsupported**: the code refuses it, or
cannot do it.

| | Status | Facts |
| --- | --- | --- |
| vLLM on Linux | tested | proxy, Quick Dream and Deep Dream (rows above); adapters served back |
| llama.cpp on Linux | tested | proxy, Quick Dream, Deep Dream from the GGUF's original weights (L40S row), Flash-Next (5090 row) |
| LM Studio on macOS | tested | end to end (README) |
| Ollama on Linux | tested in CI: install and proxy | every pull request runs Songe's install smoke test against a real Ollama in Docker (`.github/workflows/ci.yml`, `servers` job); no Dream run recorded |
| mlx-lm | untested | supported by the code; no run recorded here |
| Strata (llama.cpp-based) on Linux | tested: proxy and Quick Dream only | Deep Dream unsupported through it: Songe cannot read its GSQ-RCO GGUF, and Strata has no adapter endpoint (`/lora-adapters` 404) |
| Windows | untested | unit tests run on Windows in CI; no GPU, model server or Dream run recorded |
| Windows + llama.cpp | untested | not run |
| NVIDIA (CUDA) | tested | RTX 5090, RTX PRO 6000, L40S, H200 |
| AMD (ROCm) | untested | the code installs the PyTorch ROCm wheel matching the ROCm runtime; no run on AMD hardware. On gfx906 (MI50) the matching ROCm 5.7 wheels are older than what transformers needs (from docs, not run) |
| Apple Silicon (MLX) | tested | end to end (README); not in the memory table |
| Intel Arc (XPU) | unsupported | `memory.py`: "XPU training requires memory telemetry and is not yet supported" |
| Several GPUs | training on one card only | the trainer loads on one device (`device_map={"": device}`); `torch_options.device` picks it (e.g. `cuda:1`). Model server on one card and training on another: untested |
| Small cards (8 GB) | not measured | no hard minimum in the code. Before any measurement, the dashboard estimates the largest model as (0.9 × VRAM − 8) / 0.7 billion parameters (`capacity.py`), which is 0 for 8 GB. That estimate only orders models at `songe init`; calibration and the memory guard decide what really trains. The smallest measured trainer peak is 6.7 GB (Qwen3.5-4B, 4-bit, 4k window, `capacity.py`) |
| Vision models | unsupported | the trainer is text-only; images in a request are passed to the model server, not learned from |
| GGUF that transformers cannot read | unsupported, unless the original weights can be downloaded | Qwen3.8 (`qwen35`) GGUF: trains from the original repository (#274, L40S row). Inkling 2 (`inkling2_loop`) GGUF names no repository, so it cannot train. Songe says so and keeps its notes (#278) |
| Architecture unknown to the installed transformers / mlx-lm | unsupported | listed as "not supported yet" (`models/library.py`) |
| Embedding models | unsupported | never trained or listed |
| Qwen3.8-Flash-Next | tested on #289 | needs host RAM for the experts: fit in 117 GB with the user's server stopped, about 160 GB to keep serving during a Dream (5090 row) |
