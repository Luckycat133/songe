# Local integration with the current native learning cycle

This branch is based on upstream `59494ca71c42784d0bde9d57c948ab93b4d55a60`,
whose package version is `0.1.0a17`. It keeps the upstream version number and
the native Frontier distillation, SFD practice, batched references, and early
quality gate. Splash serving, request usage metrics, and model-specific source
ownership remain local integration points.

`ModelScheduler` is the only continuous learning dispatcher. An interrupted,
already trained Night resumes through the native worker and its durable
Journal, rather than through a separate diagnostic runner. Matching MLX adapter
checks can use a positive, measured model-load admission and the native
calibration-style guard while measuring the actual check. The load budget does
not predict the whole check. Memory reserve, actual pressure, paging,
escalation, foreground cancellation, and identity invalidation remain active.
Training and export retain their own resource admission. Unknown continuations
use the original full budget.

Frozen legacy checkpoints retain their original training data, IDs, settings,
adapters, and verdicts. Read-only compatibility verifies their source and
review bindings; it does not relabel them as newly trained scenes. Native
evaluation caches use the current protocol rather than old candidate verdicts.

For installations that required a separate full-payload Codex review, a
one-time `native_practice_review_after_rowid` boundary preserves that requirement
for existing scenes. New scenes after the boundary follow upstream kept-scene
validation, native lesson admission, and source ownership. Existing TRAIN-only
answer hints still require their complete approval and content binding. No
approval is fabricated for an old pending scene.

CPU tests, a completed optimizer run, a completed quality check, improvement,
and serving adoption are separate outcomes. Frontier distillation remains
optional and uses upstream's consent, provider test, and budget controls.
