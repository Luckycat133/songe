"""Read-only source ownership. Learner partitions do not prove experience origin.

Binding/version identity is authoritative; display-name heuristics and lesson
generality never authorize sharing. Administrative unscoped inventory is separate
from scoped learner admission. No model imports, mutations or automatic grants.
"""
import hashlib
import json
import sqlite3
from pathlib import Path

GLOBAL_RULE_GRANTS = "user_global_rule_sources"


def assistant_response_sql(column):
    """The same actual assistant-action shape steps.extract emits, not text length.

    Aggregate streaming responses use message too. Empty/null content and real
    tool calls remain valid producers; request history/delta-only/error objects
    cannot manufacture an assistant producer.
    """
    return ("CASE WHEN json_valid(" + column + ") THEN "
            "json_type(" + column + ", '$.choices')='array' AND "
            "json_array_length(" + column + ", '$.choices')=1 AND "
            "json_type(" + column + ", '$.choices[0].message')='object' AND "
            "json_extract(" + column + ", '$.choices[0].message.role')='assistant' ELSE 0 END")


class Ownership:
    def __init__(self, store, db, *, resolve=False, signals=False):
        self.learner = None
        aliases = {}
        for row in db.execute("SELECT id,config FROM models"):
            canonical, config = row[0], json.loads(row[1])
            for value in (canonical, config.get("public_model"), config.get("base_identifier"),
                          config.get("model"), (config.get("model_ref") or {}).get("serving_id"),
                          (config.get("model_ref") or {}).get("path")):
                if value:
                    aliases.setdefault(value, set()).add(canonical)
        exact = {key: next(iter(values)) if len(values) == 1 else None for key, values in aliases.items()}
        primary = db.execute("SELECT value FROM state WHERE key='primary_model'").fetchone()
        primary = json.loads(primary[0]) if primary else None
        requested = getattr(store, "model_key", None) or getattr(store, "model_id", None) or primary
        self.learner = exact.get(requested)
        self.bindings = {canonical + ":base": canonical for canonical in {value for value in exact.values() if value}}
        for row in db.execute("SELECT id,model_id,identifier FROM versions"):
            # Store encodes the primary learner as model_id="", not unknown.
            model = primary if row[1] == "" else row[1]
            values = (model, row[2])
            ambiguous = any(value in exact and exact[value] is None for value in values)
            if row[1] == "" and not exact.get(primary):
                ambiguous = True
            owners = {exact[value] for value in values if value in exact and exact[value]}
            self.bindings[row[0]] = next(iter(owners)) if len(owners) == 1 and not ambiguous else None
        self.response_owners = exact
        self.grants = {}
        grant_row = db.execute("SELECT value FROM state WHERE key=?", (GLOBAL_RULE_GRANTS,)).fetchone()
        try:
            grants = json.loads(grant_row[0]) if grant_row else {}
            for signal_id, grant in grants.items():
                ids = grant.get("exchanges")
                if (grant.get("scope") != "user_global_rule" or grant.get("confirmed_by_user") is not True
                        or not isinstance(ids, dict) or not ids):
                    continue
                valid = True
                for exchange, expected in ids.items():
                    row = db.execute("SELECT request," + assistant_response_sql("response")
                                     + " FROM exchanges WHERE id=?", (int(exchange),)).fetchone()
                    if not row or not row[1] or hashlib.sha256(row[0].encode()).hexdigest() != expected:
                        valid = False
                        break
                if valid:
                    exchanges = {int(exchange) for exchange in ids}
                    # A grant is for an existing user signal, not raw exchange
                    # permission. Validate all active copies before reading can
                    # widen, using the same predicate as signal admission.
                    sources = [json.loads(row[0]) for row in db.execute(
                        "SELECT payload FROM signals WHERE id=? AND retired_at IS NULL", (signal_id,))]
                    if sources and all(self._rule_signal_matches(source, signal_id, exchanges) for source in sources):
                        self.grants[signal_id] = exchanges
        except (AttributeError, ValueError, TypeError, OverflowError):
            self.grants = {}  # Unproven scope never widens admission.
        self.exchange_owners = {}
        self.signals = {}
        if signals and not resolve:
            for row in db.execute("SELECT id,payload FROM signals WHERE model_id=? AND retired_at IS NULL", (store.model_id,)):
                self.signals[row[0]] = json.loads(row[1])
        if resolve or signals:
            actual_model = "CASE WHEN json_valid(response) THEN json_extract(response,'$.model') END"
            query = ("SELECT id,binding," + actual_model + "," + assistant_response_sql("response")
                     + " FROM exchanges")
            if signals and not resolve:
                # Only these signals can be admitted by practice_allowed().
                # Preserve invalid references for signal_allowed() to reject;
                # integers outside SQLite's rowid range cannot own an exchange.
                ids = set()
                for signal in self.signals.values():
                    exchanges = signal.get("exchanges") if isinstance(signal, dict) else None
                    if isinstance(exchanges, dict):
                        ids.update(value for value in exchanges.values()
                                   if type(value) is int and -(1 << 63) <= value < (1 << 63))
                ids = sorted(ids)
                # This is a SQL variable budget, never a cap on total IDs.
                budget = min(900, db.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))
                batches = (ids[start:start + budget] for start in range(0, len(ids), budget))
                queries = ((query + " WHERE id IN (" + ",".join("?" for _ in batch) + ")", batch)
                           for batch in batches)
            else:
                queries = ((query, ()),)
            for statement, parameters in queries:
                for row in db.execute(statement, parameters):
                    if not row[3]:
                        self.exchange_owners[row[0]] = None
                    elif row[1] in self.bindings:
                        owner = self.bindings[row[1]]
                        self.exchange_owners[row[0]] = (None if row[2] in exact and exact[row[2]] != owner else owner)
                    else:
                        self.exchange_owners[row[0]] = exact.get(row[2])
        if signals and resolve:
            for row in db.execute("SELECT id,payload FROM signals WHERE model_id=? AND retired_at IS NULL", (store.model_id,)):
                self.signals[row[0]] = json.loads(row[1])

    @staticmethod
    def _rule_signal_matches(signal, signal_id, exchanges):
        try:
            ids = list((signal.get("exchanges") or {}).values())
            return (signal.get("id") == signal_id and signal.get("source") == "user"
                    and bool(ids) and all(type(exchange) is int for exchange in ids)
                    and set(ids) == exchanges)
        except (AttributeError, TypeError):
            return False

    def sql(self, source_expression):
        """Same ownership rule for active steps, pool, counts and revisions."""
        if not self.learner:
            return "0", ()
        known = sorted(self.bindings)
        owned = sorted(key for key, value in self.bindings.items() if value == self.learner)
        identifiers = sorted(key for key, value in self.response_owners.items() if value == self.learner)
        placeholders = lambda values: ",".join("?" for _ in values) or "NULL"
        aliases = sorted(self.response_owners)
        actual = "CASE WHEN json_valid(scope_e.response) THEN json_extract(scope_e.response,'$.model') END"
        predicate = ("EXISTS (SELECT 1 FROM exchanges scope_e WHERE scope_e.id=" + source_expression
                     + " AND (" + assistant_response_sql("scope_e.response") + ") AND ((scope_e.binding IN ("
                     + placeholders(owned) + ") AND (COALESCE(" + actual + ",'') NOT IN (" + placeholders(aliases)
                     + ") OR " + actual + " IN (" + placeholders(identifiers) + ")))"
                     + " OR (COALESCE(scope_e.binding,'') NOT IN (" + placeholders(known) + ")"
                     + " AND " + actual + " IN (" + placeholders(identifiers) + "))))")
        return predicate, (*owned, *aliases, *identifiers, *known, *identifiers)

    def reading_ids(self):
        if not self.learner:
            return set()
        own = {key for key, owner in self.exchange_owners.items() if self.learner and owner == self.learner}
        return own | {exchange for ids in self.grants.values() for exchange in ids}

    def signal_allowed(self, signal):
        try:
            if not self.learner:
                return False
            ids = list((signal.get("exchanges") or {}).values())
            if not ids or any(type(exchange) is not int for exchange in ids):
                return False
            if self.learner and all(self.exchange_owners.get(exchange) == self.learner for exchange in ids):
                return True
            return (signal.get("id") in self.grants and self._rule_signal_matches(
                signal, signal["id"], self.grants[signal["id"]]))
        except (AttributeError, TypeError):
            return False

    def practice_allowed(self, row):
        signal = self.signals.get(row.get("signal_id"))
        snapshot = row.get("signal") or {}
        return bool(signal and snapshot.get("session") == signal.get("session") and self.signal_allowed(signal))


def _frozen_component(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def frozen_practice_metadata(selected_revisions, pool, *, legacy=False):
    """Compact bound snapshot provenance; no prompt/hint bodies are retained.

    The caller binds this projection to its verified frozen snapshot and owner.
    It is never a resume, training, memory or gate-completion authorization.
    """
    from .steps import revision_id
    if type(legacy) is not bool or not isinstance(selected_revisions, dict) or not selected_revisions or not isinstance(pool, list) or not pool:
        raise ValueError("complete frozen practice provenance required")
    needed, samples = dict(selected_revisions), {}
    for step in pool:
        key, revision = step.get("id"), revision_id(step)
        if key in samples or key in needed and needed[key] != revision:
            raise ValueError("inconsistent frozen practice revisions")
        needed[key] = revision
        samples[key] = {name: _frozen_component(step.get(name) or [] if name == "tools" else step.get(name))
                        for name in ("context", "tools", "hindsight", "answer_hint", "answer_hint_reference")}
    if any(not isinstance(key, str) or not key.startswith("practice:") or type(revision) is not int or revision <= 0
           for key, revision in needed.items()):
        raise ValueError("invalid frozen practice identity")
    return {"schema": 1, "legacy": legacy, "revisions": needed, "samples": samples}


def frozen_practice_eligible(store, config, metadata):
    """Current source eligibility for a bound snapshot, even after work moves.

    Native final-step scenes retain native admission/review rules. Old walked
    base IDs retain their original messages and strict full-payload approval.
    No Night status/path is forged, and this function grants no execution mode.
    """
    try:
        import re
        from .practice.store import codex_approved, codex_review_policy, codex_review_required
        from .practice.pool import _answer_hint_bound, final_id, not_admitted
        from .practice.frame import at_step, later_steps
        if (config.learning != "dreams" or type(metadata.get("schema")) is not int or metadata["schema"] != 1
                or type(metadata.get("legacy")) is not bool):
            return False
        needed, samples = metadata["revisions"], metadata["samples"]
        if not isinstance(needed, dict) or not needed or not isinstance(samples, dict) or not samples or not set(samples) <= set(needed):
            return False
        if any(not isinstance(key, str) or not key.startswith("practice:") or type(revision) is not int or revision <= 0
               for key, revision in needed.items()):
            return False
        waiting, policy = None, None
        with store.connect() as db:
            ownership = Ownership(store, db, signals=True)
            if not ownership.learner or getattr(config, "model_key", None) != ownership.learner:
                return False
            for key, revision in needed.items():
                scene_id = key.removeprefix("practice:")
                query = ("SELECT rowid,payload FROM practice WHERE id=? AND model_id=? AND kept=1"
                         " AND COALESCE(json_extract(payload,'$.deleted'),0)!=1")
                found = db.execute(query, (scene_id, store.model_id)).fetchone()
                exact_base = found is not None
                if found is None and not metadata["legacy"]:
                    suffix = re.fullmatch(r"(.+)#s([1-9][0-9]*)", scene_id)
                    if suffix:
                        scene_id = suffix[1]
                        found = db.execute(query, (scene_id, store.model_id)).fetchone()
                if not found or found[0] != revision:
                    return False
                row = json.loads(found[1])
                if row.get("id") != scene_id or not row.get("messages") or not ownership.practice_allowed(row):
                    return False
                old_object = metadata["legacy"] or exact_base and later_steps(row) > 0
                if not old_object and final_id(scene_id, later_steps(row)) != key:
                    return False
                approved = codex_approved(row)
                if old_object:
                    if not exact_base or not approved:
                        return False
                else:
                    if waiting is None:
                        waiting, policy = not_admitted(store), codex_review_policy(store)
                    if row["signal_id"] in waiting or codex_review_required(found[0], policy) and not approved:
                        return False
                if row.get("answer_hint") is not None and (not approved or not _answer_hint_bound(row, ownership.learner)):
                    return False
                if key in samples:
                    values = {"context": row["messages"] if old_object else at_step(row),
                              "tools": row.get("tools") or [],
                              "hindsight": [{"role": "user", "content": row["teacher_note"]}],
                              "answer_hint": row.get("answer_hint"),
                              "answer_hint_reference": row.get("answer_hint_reference")}
                    if samples[key] != {name: _frozen_component(value) for name, value in values.items()}:
                        return False
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error):
        return False


def frozen_trained_eligible(night, store, config):
    """Read-only legacy eligibility for an already-trained check continuation.

    Work/phase/training restrictions stay here; the reusable provenance-only
    predicate above cannot authorize resumption or relax these restrictions.
    """
    if (config.learning != "dreams" or night.get("phase") != "check"
            or night.get("status") not in {"interrupted", "running"}
            or night.get("model_id") != store.model_id):
        return False
    try:
        from .sleep.worker import verify_work
        record = night["record"]
        if not record.get("work"):
            return False
        work = Path(record["work"])
        verify_work(work, store, night["id"])
        trained, snapshot, adapter = work / "trained.json", work / "snapshot.json", work / "adapter"
        if (trained.is_symlink() or snapshot.is_symlink() or adapter.is_symlink()
                or not trained.is_file() or not snapshot.is_file() or not adapter.is_dir()
                or not isinstance(json.loads(trained.read_text(encoding="utf-8")), dict)):
            return False
        if not any(path.is_file() and not path.is_symlink() and path.stat().st_size > 0
                   and path.suffix in {".safetensors", ".bin", ".pt", ".npz"}
                   for path in adapter.rglob("*")):
            return False
        metadata = frozen_practice_metadata(record.get("selected_revisions"),
                                            json.loads(snapshot.read_text(encoding="utf-8"))["pool"], legacy=True)
        return frozen_practice_eligible(store, config, metadata)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _unfrozen_rewind(night, store, work):
    """An owned pre-snapshot selection, never recovery of missing trained data."""
    if (night.get("status") != "interrupted" or night.get("phase") != "rewind"
            or night.get("model_id") != store.model_id):
        return False
    record = night["record"]
    trained_keys = {
        "consolidate_started", "consolidate_seconds", "iterations", "steps_learned",
        "trained_revisions", "training_rollouts", "samples", "losses", "layer_deltas",
        "memory_stage", "trained_signals",
    }
    if trained_keys.intersection(record):
        return False
    progress = record.get("data_progress") or {}
    if progress and (not isinstance(progress, dict) or progress.get("phase") != "score"):
        return False
    # Only the native pre-selection journal is permitted. Even an empty
    # checkpoint/adapter/training-plan, unknown directory or symlink is a
    # training/unknown trace, not evidence that its missing snapshot is fresh.
    names = {"songe_work.json", "experience.json", "lessons-shown.json"}
    for path in work.iterdir():
        if (path.is_symlink() or not path.is_file()
                or path.name not in names and not (path.name.startswith("lesson-") and path.suffix == ".json")):
            return False
    return (work / "experience.json").is_file()


def resume_allowed(night, store, config):
    """Recheck training-source eligibility before reusing frozen Night inputs.

    Current source eligibility, not rowid equality, is the boundary: an
    independent review or metadata update need not discard a valid checkpoint.
    Heldout, drift and fixed general anchors are evaluation/rehearsal inputs,
    not the user's errors being admitted here.
    """
    from .practice.pool import practice_steps

    if frozen_trained_eligible(night, store, config):
        return True

    if config.learning == "dreams":
        current = practice_steps(store)
    else:
        current = [step for step in store.active_steps("train") if step.get("hindsight")]
        current += store.pool()
    allowed = {step["id"] for step in current}
    record = night["record"]
    selected = record.get("selected_revisions") or {}
    if not isinstance(selected, dict) or not set(selected) <= allowed:
        return False
    work = record.get("work")
    phase = night.get("phase")
    fresh_select = phase == "select" and not selected
    if not work:
        return fresh_select  # Only an unfrozen, unselected select can start anew.
    try:
        from .sleep.worker import verify_work

        work = Path(work)
        verify_work(work, store, night["id"])
        early_rewind = _unfrozen_rewind(night, store, work)
        current_revisions = {}
        if early_rewind:
            from .steps import revision_id

            for step in current:
                current_revisions[step["id"]] = max(current_revisions.get(step["id"], 0), revision_id(step))
            if any(type(revision) is not int or current_revisions.get(key) != revision
                   for key, revision in selected.items()):
                return False
        frozen_names = ("snapshot.json", "experience.json", "checkpoint.json", "training-plan.json", "trained.json")
        fresh_select = fresh_select and not any(
            (work / name).exists() or (work / name).is_symlink() for name in frozen_names)
        for name, keys in (("snapshot", ("pool",)), ("experience", ("new", "pool"))):
            path = work / (name + ".json")
            if path.is_symlink():
                return False
            if not path.exists():
                if not fresh_select and not (early_rewind and name == "snapshot"):
                    return False
                continue
            saved = json.loads(path.read_text(encoding="utf-8"))
            for key in keys:
                steps = saved[key]
                if (not isinstance(steps, list) or any(step.get("id") not in allowed for step in steps)
                        or name == "snapshot" and key == "pool" and not steps and not fresh_select):
                    return False
                if early_rewind and any(current_revisions.get(step["id"]) != revision_id(step) for step in steps):
                    return False
            if early_rewind and name == "experience" and not (saved["new"] or saved["pool"]):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
