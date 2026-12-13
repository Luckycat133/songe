# Native Splash LoRA for Qwen4 and Qwen3.8-27B

Private build `0.1.0a17+native.4` supports a compatible Splash build with
`--lora-adapter` and `--burst-edit`. The normal model name and current Store
version remain authoritative. No separate base-only model entry is required.

Opt in separately for each supported model in the private Splash binding.
Use the corresponding DFlash2 draft for Qwen3.8-27B.

```json
{
  "splash_binary": "/absolute/installed/splash-lora-burst",
  "native_lora": true,
  "burst_edit": true
}
```

These fields extend the existing model/artifact/draft/port binding; the document's
global `splash_binary` still handles other rows. Keep an executable in a stable
installation, not a temporary worktree. The compatible private Splash build is
`1.8.1+lora-burst.2`. Keep Qwen4-specific cache settings on its own launcher.

For a current `mlx-adapter`, Songe uses that version's `artifact`/`base` and
**served** `adapter`, not `training_adapter` or a base from another binding.
Original base weights remain intact (`--weights original`). Ordinary F32 MLX
LoRA rank 1–256 is supported for Qwen4 and Qwen3.8-27B. Unsupported configurations keep the
existing native MLX path. Existing fused models and non-opted-in rows retain
previous selection behavior. A version change during cold loading resolves the
current Store version again before routing a response.

An opted-in native LoRA binding may retain a historical `artifact` on an
offline volume when the current version supplies a valid local base and
adapter. The current base, adapter and draft must still exist and pass their
usual checks. Base-only selection requires the historical artifact to exist;
Songe never substitutes a different base for an unavailable artifact.

Adapter headers/configuration and hashes are inspected once per file identity,
with a bounded 16-entry cache. File changes invalidate this cache and serving
identity. Readiness checks the owned endpoint's native LoRA digest, path,
modules, rank and scale, plus Burst enabled state; a flag alone is not evidence
that the adapter loaded. Request telemetry continues to identify the engine as
`splash`, the accepted version as its adapter revision, and learning as applied.

Splash Burst is target-verified prompt/history copying. It may accelerate edits
with long matching token spans; formatting changes can remove those matches.
Short, constrained or multi-lane requests retain DFlash2. Compare the same
input, sampling and verification settings and inspect native Burst counter
increments. Enabling it does not promise a speedup on every request.

Status and learning summaries reuse shared recording parts and session links
within a scan. Prefix hashing preserves existing conversation links without
repeatedly encoding complete histories. Pending-work counts use revision and
step metadata without preparing full training prompts. Secret filtering still
applies when prompts are prepared and avoids backtracking over long tokens.

Training, current-version pointers and normal switching are unchanged. This
serving integration neither resumes paused training nor rewrites acceptance
history. Turning off the two per-model flags restores the previous selection
path; existing learned models without a compatible fused export use native MLX.
