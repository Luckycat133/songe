# The Deep Dream benchmark

`scripts/benchmark_dream.py` answers one question with a count: after a Deep
Dream, does the model act on a lesson in scenes it has not seen, without being
shown the lesson?

It does not ask a model to judge. Every lesson comes with a pattern that says
whether an answer follows it.

## What is in it

`scripts/benchmark_dream_suite.json` holds 8 lessons for a coding agent with a
`shell` tool, each of the kind "this command, not that one":

| lesson | follows | does not |
|---|---|---|
| `pnpm` | `pnpm add zod` | `npm install zod` |
| `uv-pytest` | `uv run pytest` | `pytest` |
| `rg` | `rg send_email` | `grep -rn send_email .` |
| `git-switch` | `git switch -c fix` | `git checkout -b fix` |
| `python3` | `python3 run.py` | `python run.py` |
| `uv-add` | `uv add httpx` | `pip install httpx` |
| `docker-compose` | `docker compose up` | `docker-compose up` |
| `conventional-commit` | `git commit -m "fix: ..."` | `git commit -m "Fix ..."` |

Each lesson has 3 practice scenes to train on and 4 unseen scenes to test on,
in other projects and other words. There are also 8 requests no lesson is
about ("Show the git status.") and 6 in another stack, where a lesson would be
wrong ("Add the serde crate" in a Rust project).

The scenes are written by hand. So the benchmark measures the learning step
alone: given a correct lesson and scenes about it, does training teach it?

## Run it

```sh
uv run python -m scripts.benchmark_dream --model /path/to/model --output /tmp/bench
```

`--model` is a local model folder the training backend can load. `--output`
holds the run and `report.json`. It may be a new or empty folder, or the
folder of an earlier run, which is replaced. A folder with anything else in
it is refused and left as it is. Nothing is installed, served or written
anywhere else.

One Dream of a 0.5B model takes about five minutes on a 16-core CPU, and one
of a 7B model a few minutes on one GPU (24 GB is enough).

To try other training settings, set any `Config` field:

```sh
uv run python -m scripts.benchmark_dream --model ... --output ... \
    --set vocab_clip=0 --set learning_rate=1e-4 --dreams 4
```

`--dreams N` trains the same scenes N times, each Dream continuing the last
one's adapter. The product trains a scene in one Dream, so 1 is what it does;
more shows how the numbers move with more training. `--adopt` makes each
Dream's version the teacher of the next, as when every Dream is adopted.

## Read it

```
lesson                 trained   before  with note  dream 1
pnpm                   yes          0/4        4/4      0/4
uv-pytest              yes          0/4        4/4      0/4
rg                     yes          0/4        3/4      0/4
git-switch             yes          0/4        4/4      0/4
python3                yes          4/4        4/4      4/4
uv-add                 no           0/4        4/4      0/4
docker-compose         no           0/4        0/4      0/4
conventional-commit    yes          0/4        3/4      0/4
all trained                        4/24      22/24     4/24
all held out                        0/8        4/8      0/8

dream 1: 5 updates, loss 0.0930. Still a tool call: unseen 27/27, unrelated 8/8, other stacks 6/6. Unrelated actions changed 2/8. A lesson applied in another stack 0 -> 0/6.
         judge: yes to 5 of 8 answers that follow their lesson, and to 52 of 56 that do not; 3 wins (0 measured better), 0 losses, 0 measured better in all; its test: Not clearly better: better on 3, worse on 0
```

(Qwen2.5-0.5B on a CPU, the default settings.)

- **before**: the model as it is.
- **with note**: the same model shown the lesson, the way a practice scene's
  teacher is. Training pulls the student towards this.
- **dream N**: the trained version, not shown the lesson.
- **trained: no**: lessons the product's own split holds out
  (`practice.pool.held_out`). They are not trained, so they show what moves
  without training.
- **Still a tool call**: of the scenes the model answered with a tool call
  before, how many it still does. A version that starts answering in prose
  shows here.
- **Unrelated actions changed**: of the 8 requests no lesson is about, how many
  now get another action (`quick.differs`).
- **A lesson applied in another stack**: of the 6 requests where a lesson would
  be wrong, how many answers use one.
- **judge**: the gate's judge (`sleep.judged.does`) is asked about both answers
  at every unseen scene. The line says how often it says yes to an answer the
  pattern says follows its lesson, and to one that does not; then the wins and
  losses the gate would count, how many of the wins the pattern confirms, and
  what `gate.judged_check` makes of them.

`report.json` holds the same numbers per lesson and per Dream, the settings
used, and every answer before, with the note and after.

## Static checks on tool calls

The `rg` lesson and the 8 unrelated requests also carry a `validator` checked
by `scripts/dream_validators.py`. The existing table columns, regex counts, and
`report.json` keys stay as they are; the new lines sit beside them and add
`structured_trained` and `dimensions` to each Dream entry in `report.json`.

A reply passes a validator only when `valid` is true, it contains a parsed
`shell` tool call without input/output redirection or unsupported pipelines,
and each matching command matches that request's command, flag, count, and
target rules. Prose answers, truncated replies, malformed commands, missing
flag values, invalid flag arguments, and wrong flags fail even if the regex
sees `rg`.

For the 8 unrelated requests, `dimensions.elsewhere` counts how many tasks that
passed before fail after (`base_correct_became_wrong`) separately from how many
actions changed wording or formatting (`elsewhere.action_changed`).

The validators never run the model's commands. They check parsed structure
only, so they can catch wrong flags such as `rg -r` or `wc -c`, and they reject
forms like `cd /work/ledger && pwd` even when `/work/ledger` is already the
working directory. They also do not verify whether an `rg -t` file type exists
in the installed ripgrep configuration. A static failure should therefore be
read separately from a confirmed functional regression.

## What it does not measure

- Reading a conversation and writing practice scenes. The lessons and scenes
  are given.
- The scheduler, the memory guard, calibration and the gate's decision. The
  training is `backend.train()` on the pool `practice.pool.practice_steps`
  builds from the store, with the rehearsal set the worker builds.
- More than one kind of lesson. All eight change one command. A lesson about
  the order of steps or about when to ask is not here.
- Noise. One run is one seed, and a lesson has 4 unseen scenes: read large
  differences, not a scene or two.

## Add a lesson

Add an entry to `lessons` in the suite: an `id`, the user's `feedback`, the
`lesson`, the `follow` and `avoid` patterns (regular expressions read over
the answer's text and its tool call arguments), 3 `train` scenes and 4 `test`
scenes. `tests/test_benchmark_dream.py` has a table of answers that do and do
not follow each lesson; add a row there, so the patterns are checked.

Whether a lesson is trained or held out follows from its `id`
(`practice.pool.held_out`), as it does for a real lesson.
