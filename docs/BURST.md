# Opt-in Qwen4 Burst base serving

Local build `0.1.0a17+burst.2` (not an upstream release) adds opt-in private
Burst serving for the unadapted Qwen4 base model. It does not support learned
models or adapters, adds no new daemon, and makes no training changes.

## Scope and boundaries

- **Base versions only.** Burst is selected only after Songe's existing Store
  version resolution confirms an unadapted base version (`learned == False`).
- **Learned versions stay authoritative.** Accepted learned versions continue to
  use the existing verified fused-export or native MLX adapter selection and
  never route to Burst.
- **Readers and training bypass Burst.** Session reading (`allow_burst=False`)
  and Dream training/evaluation keep their existing paths.
- **Existing lifecycle and GPU lease.** Songe launches and stops the Burst
  server through its owned `OwnedSplash` process group (`--idle-unload 0`) under
  the shared `GPULease`, stripping inherited `DANKATTN_*`/`OPUS_*` environment
  variables and setting its fixed single-slot Burst runtime environment.
  Switching from an owned Burst process to native MLX reuses the existing
  short memory-reclamation grace on macOS without relaxing admission checks.
- **Readiness attestation and metrics.** Before serving, Songe verifies
  `/health` (`state == "up"` and integer `pid`), `/v1/models` (matching model ID
  and `max_model_len == context`), and that the reported `pid` is a child
  process of the owned server running `[engine, pack, "serve", str(context)]`.
  Request metrics record `serving_engine: "burst"` and
  `speculative_mode: "burst"`.

## Configuration (`splash-chat-bindings.json`)

Enable Burst on a model entry in the existing private `splash-chat-bindings.json`
manifest by adding an optional `base_burst` object:

```json
"base_burst": {
  "python": "/abs/path/to/venv/bin/python",
  "server": "/abs/path/to/burst_server.py",
  "engine": "/abs/path/to/burst-engine",
  "pack": "/abs/path/to/qwen4-pack",
  "context": 32768,
  "manifest_sha256": "<sha256-of-pack/manifest.json>"
}
```

Validation rules:

- `python`, `server`, and `engine` must be installed absolute regular files;
  `python` and `engine` must be executable (`python` keeps its venv path rather
  than resolving symlinks).
- `pack` must be a canonical absolute directory whose `manifest.json` matches
  `manifest_sha256` and declares `format: "opus-pack-v0"` with
  `source.repo: "Qwen/Qwen4-35B-A3B"`.
- `context` must be an explicit integer between `1024` and `1048576`.
- If `base_burst` is invalid or `manifest.json` changes, Songe records the error
  on that binding and fails closed when Burst base serving is requested, without
  blocking other models, readers, or accepted learned versions.

## Profile and usage

Burst base serving is intended to be registered as a separate
disabled-from-learning profile (`qwen/qwen4-burst-base`, public model
`songe/qwen4-burst-base`, `32768` context). Keep the original profile, current
version, adapter and model selector unchanged. This does not repack or accelerate
an existing learned version:

```sh
crouter songe --model songe/qwen4-burst-base --once
```

No throughput or latency numbers are claimed here; benchmark results must be
measured on the target machine.
