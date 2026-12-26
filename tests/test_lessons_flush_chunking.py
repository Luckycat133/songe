import json

from songe import lessons
from songe.log import Store


def test_flush_rewrites_chunks_over_sqlite_variable_limit(tmp_path):
    store = Store(tmp_path)
    total = 1200
    signal_ids = [f"sig-{i:04d}" for i in range(total)]

    with store.connect() as db:
        for i in (0, 500, 1199):
            sid = signal_ids[i]
            db.execute(
                'INSERT INTO practice(id,model_id,signal_id,payload,kept,"drop",created) VALUES (?,?,?,?,?,?,?)',
                (f"scene-{i}", store.model_id, sid, json.dumps({"id": f"scene-{i}", "signal_id": sid}), 1, None, 1.0),
            )

    store.set(lessons.KEY, {"off": [], "edits": {}, "edited_at": {}, "rewrite": signal_ids})

    gone = lessons.flush_rewrites(store)

    assert gone == 3
    assert lessons.choices(store)["rewrite"] == []
    with store.connect() as db:
        remaining = db.execute("SELECT COUNT(*) FROM practice WHERE model_id=?", (store.model_id,)).fetchone()[0]
    assert remaining == 0
