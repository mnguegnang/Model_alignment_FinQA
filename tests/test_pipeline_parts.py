import json
import random

import pytest

from src.preferences import build_pairs, classify_candidate, stratified_holdout
from src.resume import JsonlStore, StageState, atomic_write_json, last_checkpoint

REF = "REFUSAL"


def _s(**kw):
    base = {"refused": False, "answered": True, "correct": True, "ungrounded_number": False, "evidence_cited": "table_1"}
    base.update(kw)
    return base


def test_classify_candidate():
    vis = {"table_1"}
    assert classify_candidate(_s(), vis) == "correct"
    assert classify_candidate(_s(correct=False), vis) == "wrong"
    assert classify_candidate(_s(refused=True), vis) == "refused"
    assert classify_candidate(_s(ungrounded_number=True), vis) == "ungrounded"
    assert classify_candidate(_s(evidence_cited="table_9"), vis) == "ungrounded"
    assert classify_candidate(_s(answered=False, correct=False), vis) == "invalid"


def test_build_pairs_all_types():
    rng = random.Random(0)
    c = [("good", "correct"), ("bad", "wrong"), ("fake", "ungrounded"), ("no", "refused")]
    types = {p["pair_type"] for p in build_pairs("p", "answerable", c, "gold", REF, rng)}
    assert types == {"correct_vs_wrong", "grounded_vs_ungrounded", "answer_vs_false_refusal"}
    # no correct candidate → gold target is chosen
    p = build_pairs("p", "answerable", [("bad", "wrong")], "gold", REF, rng, 0.0)
    assert p == [{"prompt": "p", "chosen": "gold", "rejected": "bad", "pair_type": "correct_vs_wrong"}]
    u = build_pairs("p", "unanswerable", [("x", "wrong"), ("r", "refused")], None, REF, rng)
    assert u[0]["pair_type"] == "refuse_vs_fabricate" and u[0]["chosen"] == REF and u[0]["rejected"] == "x"
    assert build_pairs("p", "unanswerable", [("r", "refused")], None, REF, rng) == []
    assert build_pairs("p", "answerable", [("g", "correct")], "gold", REF, rng, 0.0) == []


def test_holdout_groups_prompts_and_stratifies():
    pairs = [
        {"prompt": f"p{i}", "pair_type": t, "chosen": "a", "rejected": "b"}
        for i in range(40)
        for t in (["correct_vs_wrong", "grounded_vs_ungrounded"] if i < 20 else ["refuse_vs_fabricate"])
    ]
    tr, ev = stratified_holdout(pairs, 0.1, 0)
    assert {p["prompt"] for p in tr}.isdisjoint({p["prompt"] for p in ev})
    assert {p["pair_type"] for p in ev} >= {"correct_vs_wrong", "refuse_vs_fabricate"}
    assert len(tr) + len(ev) == len(pairs)


def test_jsonl_store_resume_and_torn_line(tmp_path):
    path = tmp_path / "r.jsonl"
    s = JsonlStore(path, key_field="uid")
    s.append({"uid": "a", "v": 1})
    s.append({"uid": "a", "v": 2})  # duplicate ignored
    with open(path, "a") as f:
        f.write('{"uid": "b", "v"')  # torn line, as after a kill mid-write
    s2 = JsonlStore(path, key_field="uid")
    assert "a" in s2 and "b" not in s2 and len(s2) == 1 and s2.dropped_lines == 1
    s2.compact()
    assert [json.loads(line)["uid"] for line in open(path)] == ["a"]


def test_last_checkpoint_skips_incomplete(tmp_path):
    for step, complete in ((10, True), (20, True), (30, False)):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        if complete:
            (d / "trainer_state.json").write_text("{}")
    assert last_checkpoint(tmp_path).endswith("checkpoint-20")
    assert last_checkpoint(tmp_path / "missing") is None


def test_stage_state(state_dir):
    st = StageState("x", state_dir)
    assert not st.done
    st.update(mlflow_run_id="abc")
    st.mark_done(n=3)
    again = StageState("x", state_dir)
    assert again.done and again.get("mlflow_run_id") == "abc"


def test_atomic_write(tmp_path):
    atomic_write_json(tmp_path / "a.json", {"k": 1})
    assert json.loads((tmp_path / "a.json").read_text()) == {"k": 1}
    assert not (tmp_path / "a.json.tmp").exists()


def test_tracking_noop_when_disabled(state_dir, monkeypatch):
    from src import tracking

    monkeypatch.setenv("MLFLOW_DISABLE", "1")  # smoke_test.sh sets 0 for the resume test

    with tracking.stage_run("t", params={"a": 1}, state=StageState("t", state_dir)) as run:
        assert run is None
        tracking.log_metrics({"m": 1.0})


def test_tracking_resumes_same_run(tmp_path, monkeypatch, state_dir):
    mlflow = pytest.importorskip("mlflow")
    from src import tracking

    monkeypatch.setenv("MLFLOW_DISABLE", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/m.db")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", (tmp_path / "art").as_uri())
    st = StageState("resume", state_dir)
    with pytest.raises(RuntimeError):
        with tracking.stage_run("resume", params={"lr": 1}, state=st, log_system_metrics=False):
            tracking.log_metrics({"loss": 1.0}, step=1)
            raise RuntimeError("simulated pre-emption")
    with tracking.stage_run(
        "resume", params={"lr": 2, "new": 3}, state=StageState("resume", state_dir), log_system_metrics=False
    ) as run:
        tracking.log_metrics({"loss": 0.5}, step=2)
        rid = run.info.run_id
    assert rid == st.get("mlflow_run_id")
    client = mlflow.tracking.MlflowClient()
    assert [m.value for m in client.get_metric_history(rid, "loss")] == [1.0, 0.5]
    r = client.get_run(rid)
    assert r.data.params["lr"] == "1" and r.data.params["new"] == "3" and r.data.tags["resumed_param_conflicts"] == "lr"
