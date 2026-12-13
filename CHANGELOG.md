# Changelog

What changed in each release of Songe, from the pull requests merged into
`main`. Numbers are pull requests. Versions are on
[PyPI](https://pypi.org/project/songe/#history); tags are `v<version>`.

## 0.1.0a17+native.4 (private build)

- Support Qwen3.8-27B with its existing F32 MLX adapter and DFlash2 on Splash
  `1.8.1+lora-burst.2`. Keep the current Store version and native MLX fallback.
- Accept the nested `model.language_model.layers` prefix in adapter tensors.

## 0.1.0a17+native.3 (private build)

- Count dashboard practice work from metadata without preparing training prompts.
- Reuse learning summaries across live status changes and executor threads,
  while retaining database-write and learning-window invalidation.

## 0.1.0a17+native.2 (private build)

- Compute long-session prefix hashes in a single pass while preserving the
  legacy protocol digest.
- Avoid regex backtracking on long tokens during secret assignment redaction
  while preserving nested secret filtering.
- Reuse historical sessions and evidence in batches when building status and
  learning summaries.
- Allow offline historical uniform `native_lora` bases to route through a
  strictly validated local current base and adapter, while preventing base-only
  routes from starting a missing base.

## 0.1.0a17+native.1 (private build)

- Serve a current Qwen4 MLX adapter through compatible native Splash using the
  Store version's exact base and served adapter. Preserve version selection,
  training and other model routes; unsupported adapters retain native MLX.
- Allow opt-in per-model Splash binary and Burst flags, verify the engine's
  loaded adapter receipt, and recheck current versions after cold loads.
- Cache adapter inspection by file identity; no fused model or base-only alias
  is needed. See [native Splash LoRA](docs/NATIVE_SPLASH_LORA.md).

## Unreleased

### Local integration
- Explicit positive MLX export admission uses the matched whole export
  envelope and current owned physical consumption. The subprocess launcher
  respects that remaining-headroom budget instead of adding the model-resident
  parent as a second interpreter estimate; unknown exports retain their fallback.
- Retirement-triggered rebuilds use the learner's existing source ownership
  and learning cutoff. Retiring another model's experience does not schedule
  this model to rebuild.
- Versioned rebuild identities ignore calibration and interface settings while
  retaining training, base, generation and environment changes. Legacy completed
  attempts remain recognizable from their original completion evidence.
- An owned pre-selection memory deferral can resume the same Night before its
  snapshot exists. Any training trace, stale source or unknown work file keeps
  the stricter frozen-work checks.

### Privacy and undo
- Keys and passwords in a conversation are never learned: lessons, Quick
  Dream notes and practice scenes keep `[REDACTED]` in their place; the
  recordings themselves are unchanged (#311).
- A chat sent with `X-Songe-Learn: off`, or with `#nolearn` in its system
  prompt or a message, is answered but not recorded (#314).
- `songe preferences [MODEL]` lists the notes new sessions get and
  `--remove N` takes one out; the page can delete the recordings (it asks
  first); undo, remove and forget each say what they keep (#313).

### New
- Practice for a service agent (mail, calendar) uses only the tool names it
  was given (#354).

### Learning
- Check: with Frontier distillation on, the answer in use gets one cloud
  verdict a Dream, not one per strength (#357); a first Dream reuses the
  original model's answers for its health measure (#361); cold references are
  sampled in batches (#345).
- The page shows a Deep Dream's check progress, and names it when a press is
  refused (#387).

### Machines and model servers
- Deep Dream disk space for NF4/FP4 checkpoints is budgeted from the original
  matrix shapes, not the packed ones (#386).
- Captured records whose optional tool lists are null are read as empty
  (#374).
- Dependencies: the python group updated (#375).

### Docs
- README, DESIGN and ROADMAP agree on Ollama, Linux and Windows support,
  the optional cloud model and the tagline (#329).

## 0.1.0a17 (2026-12-01)

### New
- Several GPUs: a Deep Dream splits the model's layers over the chosen GPUs,
  each one watched (#376); by default it may use every GPU and uses as few as
  hold the model (#380); the Deep Dream panel chooses which (#381).
- Import Previous Lessons: a new model can take the lessons of the user's
  other models (#368, #382).
- Benchmark: what a Deep Dream teaches, counted on unseen scenes (#346).

### Frontier distillation
- On Claude Code or Codex, the cloud judge answers many items per call, and
  Codex's cost is said as it is (#369); the reference-answer question names
  the action due (#365).
- Phone numbers written with a national trunk 0 are redacted too (#355).
- README: release note for Frontier distillation (#350).

### Fixes
- A model named by editing `config.toml` is served and learns, not a 502
  (#366); status and idle fixes from a live end-to-end test (#367).
- Songe's own serving is parked before a Dream is refused for memory (#378);
  a stopped child's process group leader is kept until it ends (#359).
- Flash-Next: the LoRA export's disk budget, and checkpoint pages released
  (#371).
- Ollama on Windows: a relayed answer is no longer half a second late (#363).

## 0.1.0a16 (2026-11-30)

### Frontier distillation (optional, off by default)
- `songe distill on|off|status|test` (earlier `songe cloud`): the nightly
  Dream learns with a cloud model you choose, through an API or your Claude
  Code or Codex login (#185, #352). It judges the check (#186) and writes
  reference answers for practice that the local model rewrites in its own
  words (#348). Secrets, email addresses, phone numbers and IP addresses are
  redacted, and spending or calls stop at a nightly budget (#349).

### New
- Codex CLI: Songe serves the Responses API (`/v1/responses`) (#284).
- GGUF models: when the file's architecture cannot be trained, Songe can
  download the original weights it names and train from those
  (`songe models MODEL download`) (#274); an architecture nothing can train
  says so and keeps its notes (#278).
- Deep Dream report: per habit, answers that followed it before and after,
  notes that left the prompt, and why a strength was refused, on the page and
  in `songe status` (#287); with every Dream's drift from the original
  against its limit (#315), training and check time apart, and the words each
  habit came from (#318).
- Training: Qwen3.8-Flash-Next on a 32 GB card, experts packed to 4 bits in
  host RAM (#289); Inkling-2 Deep Dreams train (#239, #246); FP8 checkpoints
  load as stored (#280).
- Lessons the user picks: the Deep Dream panel, a lesson turned off or
  reworded, where each one comes from (#341).
- Agents: Aider (#92) and Continue (#282) in `songe init`; llama-swap as a
  llama.cpp source (#83).
- `songe doctor` warns when a GPU has no PyTorch, and when llama.cpp needs a
  `llama-server` that is not installed (#312); `songe sleep` says why nothing
  can train (#316).
- `songe status --training`: the resolved Deep Dream settings and where they
  come from (#127, #129).
- Recordings: repeated parts stored once, kept under 2 GB, deleting only what
  was learned from (#101, #102).

### Learning
- Reading: notes only from what the user wrote (#295); a wish said once, said
  about one kind of thing, or limited to now is handled as such (#177, #234,
  #253); a newer wish retires the note it changes (#162, #254); a chat
  client's own requests (Open WebUI tasks, SillyTavern summaries) are not the
  user (#308); a user who says the same thing twice said it twice (#307); a tool's results and failed commands are read (#134, #154).
- Quick Dream: notes in the user's own words, ten sentences at most (#147,
  #149); the request at hand wins over a note (#161); a new chat gets the
  current notes (#242).
- Practice: trains the step a lesson is about (#348); scenes use the
  agent's own tool names and call its own tools (#247, #339); plain chats practise
  new requests of the same kind (#151); a rejected Dream's scenes are trained
  again with the next ones (#153).
- Training: one lesson counts once, whatever its length or number of scenes
  (#137); a sample whose recompute differs is passed over, not the Dream
  (#235).
- Check: each answer judged on its own against the user's feedback (#178);
  the candidate judged as the user would be served (#190); an undecided judge
  is a tie (#119, #182); a note leaves the prompt only when the new version
  follows it without the note (#189); drift and agreement measured beside the
  verdict (#122, #138, #139); several times faster (#109, #117).

### Machines and model servers
- Memory: the guard, PSI and page-cache readings on Linux, Windows commit
  charge, unified-memory GPUs (GB10, Jetson) (#112, #113, #221, #244, #259,
  #260, #265, #268, #302); a memory wait that a dropped boundary no longer
  stops, and Cancel reaches a waiting Dream (#338).
- A Qwen Deep Dream without fast linear-attention kernels says so (#340).
- Lower peaks: GGUF to bf16 and LoRA merges one tensor at a time (#293, #298,
  #299); 4-bit training no longer fails on the head's chunks (#291).
- llama.cpp: no 502 for requests right after a Dream (#237); wait for
  llama-server to release memory (#290). vLLM: Songe's own endpoint for the
  first trained version (#172). Ollama: background work never loads a model
  (#225).
- Windows: Task Scheduler launcher, long paths, a coarse clock (#158, #165,
  #212, #214).

### Page and terminal
- Terse lines, every word from `wording.json` (#248, #249, #250); a model
  that cannot learn says so once (#208, #213); waits for idle time, disk,
  memory or tool results say so (#192, #210, #228, #251).
- A model server's failure is explained in the 502 the agent gets (#229).

### Docs
- README: LoRA and the whole pipeline first (#321); installing on an NVIDIA
  or AMD GPU, and `llama-server` for llama.cpp (#330).
- New: how the check judges (`docs/CHECK.md`, #319), a FAQ (`docs/FAQ.md`,
  #320), one lesson followed through a real run (`docs/EXAMPLE.md`, #326),
  measured memory per card and what is tested (`docs/HARDWARE.md`, #327).

### Fixes
- Streamed answers are no longer cut at U+2028, U+2029 or U+0085 (#303).
- Scheduler: a failed probe is recorded as one; a tick that waited for the
  lock does not finish a child already finished (#304, #305).
- A long tool call in the hindsight no longer cuts off the user's reply
  (#306).
- Tests: the PyTorch gradient checks allow float32 rounding (#310, #328,
  #332).

## 0.1.0a15 (2026-11-22)

- Train a 27B on a 32 GB GPU: frozen weights kept small, offloaded to host
  RAM (#42); Inkling-2-Mini on a 32 GB GPU with its NVFP4/MXFP8 experts
  packed (#44); long conversations on Inkling-2 (#55).
- Init picks a model this machine can train, or leaves auto-dream off (#97);
  agent-facing names, why a model is missing, nothing written before yes
  (#98).
- Dashboard: what this machine can train and each model's training window
  (#56); responsive with long sessions (#94).
- Reading long agent sessions faster (#96); each lesson practised once, the
  task prompt not read as a correction (#95).
- Ollama: tags made with `ollama create` found (#50), context of each loaded
  model told to agents (#49), told apart from servers sharing `/api/version`
  (#77). LM Studio loads a model with room for the agent's prompt (#80).
- Memory: held stops and swap room said and kept (#87, #88); no measuring,
  training or swap while a Dream is still reading (#84).
- Fixes: GGUF LoRA export for text-only Qwen3.5 (#43), 4-bit loading for
  Qwen2.5-style models (#76), a Deep Dream resumed after a restart (#89, #91).
- CI: real llama.cpp and Ollama smoke tests, Python 3.13 to 3.15 (#54, #75).

## 0.1.0a14 (2026-11-21)

- Rollback in sight, and undo for Quick Dreams (#6).
- Init shows every model, and opencode keeps its own model (#5); says plainly
  that a `songe/` model must be picked (#21).
- Requests no version claims go to the user's own server (#16).
- Init and uninstall on Linux without a systemd user manager (#18).
- llama.cpp: agents get the context llama-server really runs with (#28).
- Doctor: single-file model sizes, agents without a Songe provider (#30, #33).
- GPU load shown while a Dream runs (#7).
- Release check: one real Deep Dream on a GPU before publishing (#23); install
  smoke test and dashboard check on every pull request (#22).
- README, roadmap, CONTRIBUTING and the community testing board (#1, #2, #3,
  #14, #20).

## 0.1.0a13 (2026-11-20)

- First public release: the proxy, recordings, Quick and Deep Dreams,
  `songe init`, the dashboard, macOS, Linux and Windows.
