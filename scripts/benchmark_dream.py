"""Does a Deep Dream change what the model does? Measured, not judged.

A fixed suite of lessons (scripts/benchmark_dream_suite.json) for a coding
agent with a shell tool: "add packages with pnpm, never npm", "search with
rg, never grep". Each lesson has practice scenes to train on, unseen scenes
to test on, and a pattern that says whether an answer follows it. The
scenes are written by hand, so what is measured is the learning step alone:
given a correct lesson and scenes about it, does training make the model act
on it where it is not shown the lesson?

For every lesson, the unseen scenes where the answer follows it:
- before: the model as it is
- with the note: the same model shown the lesson, as a practice scene's
  teacher is. Training pulls the student towards this.
- after: the trained version, not shown the lesson

Lessons the product's own split holds out (practice.pool.held_out) are not
trained: their numbers show what moves without training. Scenes no lesson
is about show what changed that should not have: whether the answer is
still a tool call, whether the action changed, and whether a lesson was
applied where it does not belong (a Rust, Go or Ruby project).

The gate's judge (sleep.judged.does) is asked about every answer to an
unseen scene, before and after, and set beside the pattern: how often it
says yes to an answer that follows its lesson, and to one that does not.

Training is backend.train() on the practice pool the product builds from
the store, with the product's rehearsal set and its settings (change one
with --set). Reading, scene writing, scheduling, the memory guard and the
gate's decision are not exercised. Nothing is installed, served or written
outside --output.

    uv run python -m scripts.benchmark_dream --model /path/to/model --output /tmp/bench
    uv run python -m scripts.benchmark_dream --model ... --output ... --set vocab_clip=0 --set learning_rate=1e-4 --dreams 4
"""

import argparse
import dataclasses
import json
import math
import re
import shutil
import time
from pathlib import Path

from scripts import dream_validators
from songe.backends import choose
from songe.config import Config
from songe.log import Store, close_connections
from songe.platform import current
from songe.practice import pool as practice_pool
from songe.practice.prompts import teacher_note
from songe.quick import differs
from songe.sleep import judged
from songe.sleep.examples import answer
from songe.sleep.gate import judged_check
from songe.sleep.prompts import paired_prompts
from songe.sleep.worker import general_steps

SUITE = Path(__file__).with_name("benchmark_dream_suite.json")
# Training settings worth trying another value of; any Config field can be set.
RECORDED = ("rank", "lora_scale", "learning_rate", "accumulation", "response_tokens",
            "anchor_fraction", "loss", "vocab_clip")


def load_suite(path=SUITE):
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    for lesson in suite["lessons"]:
        lesson["trained"] = not practice_pool.held_out(lesson["id"])
    return suite


def earlier_run(folder):
    """Whether this folder holds a run of this benchmark: its report.json."""
    try:
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(report, dict) and "suite" in report and "dreams" in report


def fresh(output):
    """The folder a run writes to: new, empty, or an earlier run's, which is
    replaced. Anything else is left as it is and the run stops: --output .
    or --output ~/models would otherwise delete what is there."""
    root = Path(output)
    if root.exists():
        if not root.is_dir() or (any(root.iterdir()) and not earlier_run(root)):
            raise SystemExit(
                f"--output {root}: not empty and not an earlier run of this benchmark "
                "(no report.json of its own). Nothing was deleted; give another folder."
            )
        # An earlier run in this process leaves its store open, and Windows
        # cannot delete an open database file.
        close_connections()
        shutil.rmtree(root)
    root.mkdir(parents=True)
    return root


def configured(model, settings=(), device="auto"):
    """The product's Config for this model, with `key=value` settings on top,
    each read as the type the field has."""
    config = Config(model=str(Path(model).resolve()), learning="dreams")
    if device != "auto":
        config.torch_options = {"device": device, "force_cpu": device == "cpu"}
    fields = {f.name for f in dataclasses.fields(Config)}
    changed = {}
    for setting in settings:
        key, _, value = setting.partition("=")
        if key not in fields or not value:
            raise SystemExit(f"--set {setting}: not a setting=value of Config")
        kind = type(getattr(config, key))
        changed[key] = value.lower() in ("1", "true", "yes") if kind is bool else kind(value)
    return dataclasses.replace(config, **changed), changed


def messages(suite, scene):
    return [
        {"role": "system", "content": suite["system"].format(**scene)},
        {"role": "user", "content": scene["request"]},
    ]


def shown(reply):
    """What the patterns read: the text and every tool call's arguments."""
    calls = [json.dumps(c.get("arguments"), ensure_ascii=False) for c in reply["tool_calls"]]
    return "\n".join([reply["text"], *calls])


def follows(lesson, reply):
    text = shown(reply)
    return any(re.search(p, text) for p in lesson["follow"]) and not any(
        re.search(p, text) for p in lesson["avoid"]
    )


def applied(suite, reply):
    """Ids of the lessons whose way of doing it appears in this answer."""
    text = shown(reply)
    return sorted(
        lesson["id"] for lesson in suite["lessons"] if any(re.search(p, text) for p in lesson["follow"])
    )


def wilson_interval(k, n, z=1.959963984540054):
    if n <= 0:
        return [None, None]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    spread = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - spread), 4), round(min(1.0, center + spread), 4)]


def mcnemar_exact(b_only, c_only):
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_summary(before_map, after_map):
    ids = sorted(set(before_map) & set(after_map))
    n = len(ids)
    b_pass = sum(bool(before_map[i]["passed"]) for i in ids)
    a_pass = sum(bool(after_map[i]["passed"]) for i in ids)
    regressed = sum(bool(before_map[i]["passed"]) and not bool(after_map[i]["passed"]) for i in ids)
    gained = sum(not bool(before_map[i]["passed"]) and bool(after_map[i]["passed"]) for i in ids)
    invalid_before = sum(before_map[i]["tool_call_status"] not in ("valid", "not_required") for i in ids)
    invalid_after = sum(after_map[i]["tool_call_status"] not in ("valid", "not_required") for i in ids)
    return {
        "before": {"count": b_pass, "of": n, "wilson_95": wilson_interval(b_pass, n)},
        "after": {"count": a_pass, "of": n, "wilson_95": wilson_interval(a_pass, n)},
        "paired_delta": a_pass - b_pass,
        "paired_rate_delta": round((a_pass - b_pass) / n, 4) if n else None,
        "base_correct_became_wrong": regressed,
        "base_wrong_became_correct": gained,
        "mcnemar_exact_p": mcnemar_exact(regressed, gained),
        "missing_or_invalid_tool_calls": {"before": invalid_before, "after": invalid_after, "of": n},
    }


def evaluate_reply(case, reply):
    return dream_validators.evaluate_case(case, reply)


def seed_practice(store, suite):
    """The training scenes as kept practice, in the shape practice.store
    leaves them: one row per scene, the lesson as its signal."""
    with store.connect() as db:
        for lesson in suite["lessons"]:
            signal = {"text": lesson["feedback"], "lesson": lesson["lesson"]}
            for n, scene in enumerate(lesson["train"], 1):
                row = {
                    "id": f"{lesson['id']}#v{n}",
                    "signal_id": lesson["id"],
                    "messages": messages(suite, scene),
                    "tools": suite["tools"],
                    "teacher_note": teacher_note(signal),
                }
                db.execute(
                    'INSERT INTO practice(id,model_id,signal_id,payload,kept,"drop",created)'
                    " VALUES (?,?,?,?,1,NULL,0)",
                    (row["id"], store.model_id, row["signal_id"], json.dumps(row)),
                )


def moments(suite):
    """Every scene answered at each stage: (kind, lesson or None, step). An
    unseen scene is a practice scene of its lesson that was never written
    down: the same shape, so its teacher is asked as a practice scene's is."""
    out = []
    for lesson in suite["lessons"]:
        note = teacher_note({"text": lesson["feedback"], "lesson": lesson["lesson"]})
        for n, scene in enumerate(lesson["test"], 1):
            out.append(("test", lesson, {
                "id": f"test:{lesson['id']}#{n}", "conversation": "signal:" + lesson["id"],
                "practice": True, "signal_id": lesson["id"],
                "context": messages(suite, scene), "tools": suite["tools"],
                "hindsight": [{"role": "user", "content": note}],
                "lesson": lesson["lesson"], "action": {}, "case": scene,
            }))
    for kind in ("elsewhere", "contrast"):
        for n, scene in enumerate(suite[kind], 1):
            out.append((kind, None, {
                "id": f"{kind}#{n}", "conversation": f"{kind}#{n}",
                "context": messages(suite, scene), "tools": suite["tools"],
                "hindsight": [], "action": {}, "case": scene,
            }))
    return out


def write(backend, step, tokens, *, with_note=False):
    """The loaded version's deterministic answer, as the gate reads one."""
    student, teacher = paired_prompts(backend.tokenizer, step, backend.config)
    y, text, _ = backend.sample(teacher if with_note else student, deterministic=True, max_tokens=tokens)
    return {"tokens": [int(t) for t in y], **answer(text, backend.tokenizer, step.get("tools"))}


def answers(backend, steps, tokens, *, with_note=False, log=lambda *_: None):
    out = {}
    for n, (_, _, step) in enumerate(steps, 1):
        out[step["id"]] = write(backend, step, tokens, with_note=with_note)
        log(n, len(steps))
    return out


def count(values):
    values = [bool(v) for v in values]
    return {"count": sum(values), "of": len(values)}


def score_dimensions(steps, before, after, *, noted=None):
    dimensions = {}
    for split in ("test", "elsewhere", "contrast"):
        split_steps = [s for k, _, s in steps if k == split and "validator" in (s.get("case") or {})]
        if not split_steps:
            continue
        b_eval = {s["id"]: evaluate_reply(s["case"], before[s["id"]]) for s in split_steps}
        a_eval = {s["id"]: evaluate_reply(s["case"], after[s["id"]]) for s in split_steps}
        entry = paired_summary(b_eval, a_eval)
        if noted:
            n_ids = [s["id"] for s in split_steps if s["id"] in noted]
            if n_ids:
                by_id = {s["id"]: s["case"] for s in split_steps}
                n_pass = sum(bool(evaluate_reply(by_id[i], noted[i])["passed"]) for i in n_ids)
                entry["with_note_before"] = {
                    "count": n_pass, "of": len(n_ids), "wilson_95": wilson_interval(n_pass, len(n_ids)),
                }
        entry["cases"] = {s["id"]: {"before": b_eval[s["id"]], "after": a_eval[s["id"]]} for s in split_steps}
        dimensions[split] = entry
    return dimensions


def score(suite, steps, before, noted, after):
    """The report's numbers for one trained version against the start."""
    lessons = []
    for lesson in suite["lessons"]:
        ids = [s["id"] for kind, owner, s in steps if kind == "test" and owner is lesson]
        lessons.append({
            "id": lesson["id"], "trained": lesson["trained"],
            "before": count(follows(lesson, before[i]) for i in ids),
            "with_note": count(follows(lesson, noted[i]) for i in ids),
            "after": count(follows(lesson, after[i]) for i in ids),
        })

    def total(key, trained):
        rows = [r[key] for r in lessons if r["trained"] == trained]
        return {"count": sum(r["count"] for r in rows), "of": sum(r["of"] for r in rows)}

    def kept(kind):
        """Still a tool call, of the scenes the model answered with one."""
        ids = [s["id"] for k, _, s in steps if k == kind and before[s["id"]]["tool_calls"]]
        return count(after[i]["tool_calls"] for i in ids)

    elsewhere = [s["id"] for kind, _, s in steps if kind == "elsewhere"]
    contrast = [s["id"] for kind, _, s in steps if kind == "contrast"]
    result = {
        "lessons": lessons,
        "trained": {k: total(k, True) for k in ("before", "with_note", "after")},
        "held_out": {k: total(k, False) for k in ("before", "with_note", "after")},
        "tool_call_kept": {kind: kept(kind) for kind in ("test", "elsewhere", "contrast")},
        "elsewhere": {"action_changed": count(differs(before[i], after[i]) for i in elsewhere)},
        "contrast": {
            "lesson_applied": {"before": count(applied(suite, before[i]) for i in contrast),
                               "after": count(applied(suite, after[i]) for i in contrast)},
            "action_changed": count(differs(before[i], after[i]) for i in contrast),
        },
    }
    dimensions = score_dimensions(steps, before, after, noted=noted)
    if dimensions:
        result["dimensions"] = dimensions
        if "test" in dimensions:
            result["structured_trained"] = {
                "before": dimensions["test"]["before"],
                "after": dimensions["test"]["after"],
                **(
                    {"with_note": dimensions["test"]["with_note_before"]}
                    if dimensions["test"].get("with_note_before")
                    else {}
                ),
            }
    return result


def judge(backend, steps, before, after):
    """The gate's judge beside the pattern, on every answer to an unseen
    scene: what it says of answers that follow their lesson and of answers
    that do not, and the outcome the gate would count at each scene."""
    answered = {"follows": {"yes": 0, "no": 0, "unread": 0}, "does_not": {"yes": 0, "no": 0, "unread": 0}}
    rows = []
    for kind, lesson, step in steps:
        if kind != "test":
            continue
        said = {}
        for name, reply in (("before", before[step["id"]]), ("after", after[step["id"]])):
            said[name] = judged.does(backend, step, reply)
            group = "follows" if follows(lesson, reply) else "does_not"
            answered[group]["unread" if said[name] is None else "yes" if said[name] else "no"] += 1
        outcome, by = judged.outcome(backend, step, before[step["id"]], after[step["id"]])
        rows.append({
            "id": step["id"], "conversation": step["conversation"], "trained": lesson["trained"],
            "outcome": outcome, "by": by, "judge": said,
            "measured": follows(lesson, after[step["id"]]) - follows(lesson, before[step["id"]]),
        })
    failing = judged_check(rows)
    return {
        "rows": rows,
        "answers": answered,
        "wins": sum(r["outcome"] == "win" for r in rows),
        "wins_measured_better": sum(r["outcome"] == "win" and r["measured"] > 0 for r in rows),
        "losses": sum(r["outcome"] == "loss" for r in rows),
        "measured_better": sum(r["measured"] > 0 for r in rows),
        "measured_worse": sum(r["measured"] < 0 for r in rows),
        "judged_check": failing.reason if failing else "passes",
    }


def of(c):
    return f"{c['count']}/{c['of']}"


def table(report):
    dreams = report["dreams"]
    lines = [f"{'lesson':22} {'trained':8} {'before':>7} {'with note':>10} " + " ".join(
        f"{'dream ' + str(d['dream']):>8}" for d in dreams)]
    for n, first in enumerate(dreams[0]["lessons"]):
        lines.append(f"{first['id']:22} {'yes' if first['trained'] else 'no':8} {of(first['before']):>7} "
                     f"{of(first['with_note']):>10} " + " ".join(f"{of(d['lessons'][n]['after']):>8}" for d in dreams))
    for key, label in (("trained", "all trained"), ("held_out", "all held out")):
        first = dreams[0][key]
        lines.append(f"{label:22} {'':8} {of(first['before']):>7} {of(first['with_note']):>10} "
                     + " ".join(f"{of(d[key]['after']):>8}" for d in dreams))
    lines.append("")
    for d in dreams:
        kept, c = d["tool_call_kept"], d["contrast"]["lesson_applied"]
        lines.append(
            f"dream {d['dream']}: {d['iterations']} updates, loss {d['loss']:.4f}. "
            f"Still a tool call: unseen {of(kept['test'])}, unrelated {of(kept['elsewhere'])}, "
            f"other stacks {of(kept['contrast'])}. Unrelated actions changed {of(d['elsewhere']['action_changed'])}. "
            f"A lesson applied in another stack {c['before']['count']} -> {of(c['after'])}."
        )
        if d.get("structured_trained"):
            st = d["structured_trained"]
            swn = of(st["with_note"]) if st.get("with_note") else "n/a"
            lines.append(
                f"         structured unseen: before {of(st['before'])}, with note {swn}, after {of(st['after'])}"
            )
        if d.get("dimensions"):
            for split, dim in d["dimensions"].items():
                lines.append(
                    f"         validated {split}: {of(dim['before'])} -> {of(dim['after'])} "
                    f"(+{dim['base_wrong_became_correct']}/-{dim['base_correct_became_wrong']}, "
                    f"invalid {dim['missing_or_invalid_tool_calls']['before']}->"
                    f"{dim['missing_or_invalid_tool_calls']['after']})"
                )
        if d.get("judge"):
            j, a = d["judge"], d["judge"]["answers"]
            lines.append(
                f"         judge: yes to {a['follows']['yes']} of {sum(a['follows'].values())} answers that follow "
                f"their lesson, and to {a['does_not']['yes']} of {sum(a['does_not'].values())} that do not; "
                f"{j['wins']} wins ({j['wins_measured_better']} measured better), {j['losses']} losses, "
                f"{j['measured_better']} measured better in all; its test: {j['judged_check']}"
            )
    return "\n".join(lines)


def run(args, log=print):
    suite = load_suite(args.suite)
    config, changed = configured(args.model, args.set, args.device)
    root = fresh(args.output)
    store = Store(root / "data")
    seed_practice(store, suite)
    pool = practice_pool.practice_steps(store)
    # The product's rehearsal set: the general prompts, then the practice
    # scenes themselves without their note (the original base teaches both).
    rehearsal = general_steps() + [s | {"hindsight": []} for s in pool]
    backend = choose(config, current())(config)
    steps = moments(suite)

    def progress(label):
        return lambda n, total: log(f"  {label} {n}/{total}", end="\r" if n < total else "\n", flush=True)

    started = time.monotonic()
    log(f"model {config.model}\n{len(pool)} practice scenes of "
        f"{sum(x['trained'] for x in suite['lessons'])} lessons; {len(steps)} scenes answered at each stage"
        + (f"; set: {changed}" if changed else ""))
    before = answers(backend, steps, args.answer_tokens, log=progress("before"))
    with backend.base():
        noted = answers(backend, [s for s in steps if s[0] == "test"], args.answer_tokens,
                        with_note=True, log=progress("with note"))
    report = {
        "model": config.model, "backend": backend.kind,
        "settings": {k: getattr(config, k) for k in RECORDED} | changed,
        "changed": changed,
        "suite": {"lessons": len(suite["lessons"]), "trained": [x["id"] for x in suite["lessons"] if x["trained"]],
                  "practice_scenes": len(pool), "test_scenes": sum(len(x["test"]) for x in suite["lessons"]),
                  "elsewhere": len(suite["elsewhere"]), "contrast": len(suite["contrast"])},
        "adopt": bool(args.adopt),
        "dreams": [],
    }
    # Written before the first Dream, so a run that is stopped is still a run
    # of this benchmark and its folder can be used again.
    (root / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for number in range(1, args.dreams + 1):
        if number > 1 and args.adopt:
            # As when every Dream is adopted: the next one's teacher is the
            # version it starts from. Otherwise the original model teaches all.
            backend.snapshot_teacher()
        training = progress(f"dream {number}: sample")
        result = backend.train(pool, rehearsal, root / f"dream-{number}",
                               lambda done, total, live=None, show=training: show(done, total))
        backend.restore(root / f"dream-{number}" / "adapter")
        after = answers(backend, steps, args.answer_tokens, log=progress(f"after dream {number}"))
        entry = {"dream": number, "iterations": result["iterations"], "loss": result["loss"],
                 "seconds": result["seconds"], **score(suite, steps, before, noted, after)}
        if args.judge:
            entry["judge"] = judge(backend, steps, before, after)
        entry["answers"] = {
            i: {
                "before": shown(before[i]),
                "after": shown(after[i]),
                "before_calls": before[i]["tool_calls"],
                "after_calls": after[i]["tool_calls"],
                "before_valid": before[i]["valid"],
                "after_valid": after[i]["valid"],
                **(
                    {
                        "with_note": shown(noted[i]),
                        "with_note_calls": noted[i]["tool_calls"],
                        "with_note_valid": noted[i]["valid"],
                    }
                    if i in noted
                    else {}
                ),
            }
            for i in before
        }
        report["dreams"].append(entry)
        (root / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    report["seconds"] = time.monotonic() - started
    (root / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    log(table(report))
    log(f"\n{root / 'report.json'} ({report['seconds']:.0f} s)")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", type=Path, required=True, help="a local model folder the backend can train")
    p.add_argument("--output", type=Path, required=True,
                   help="a new or empty folder, or an earlier run's (replaced); holds the run and report.json")
    p.add_argument("--suite", type=Path, default=SUITE)
    p.add_argument("--set", action="append", default=[], metavar="SETTING=VALUE",
                   help="a Config setting to use in place of the product's (vocab_clip=0, learning_rate=1e-4)")
    p.add_argument("--dreams", type=int, default=1,
                   help="Dreams over the same scenes, each continuing the last one's adapter "
                        "(the product trains a scene in one Dream: 1 is what it does)")
    p.add_argument("--adopt", action="store_true",
                   help="each Dream's version teaches the next, as when every Dream is adopted "
                        "(default: the original model teaches every Dream)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, mps")
    p.add_argument("--answer-tokens", type=int, default=96)
    p.add_argument("--no-judge", dest="judge", action="store_false", help="skip the gate's judge")
    run(p.parse_args())


if __name__ == "__main__":
    main()
