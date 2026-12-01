# the shared runner: statuses, resume, hash checks and the leakage canary
import helpers
import pytest

from eventflow.evaluate import evaluate_cv
from eventflow.runner import LeakageError, RunChanged, check_no_peeking, run_cv, run_folder


def with_model(cfg, name, spec):
    return {**cfg, "name": name, "model": spec}


def test_all_folds_succeed_and_get_saved(cfg):
    run = with_model(cfg, "r_ok", {"type": "test_uniform"})
    status = run_cv(run, seed=0)
    assert {v["status"] for v in status.values()} == {"success"}
    out = run_folder(run, 0)
    assert len(list(out.glob("fold_*.parquet"))) == 5
    assert (out / "run.json").exists() and (out / "status.json").exists()


def test_resume_skips_finished_folds(cfg):
    run = with_model(cfg, "r_resume", {"type": "test_uniform"})
    run_cv(run, seed=0)
    before = helpers.Uniform.fits
    status = run_cv(run, seed=0)
    assert helpers.Uniform.fits == before  # nothing was trained again
    assert {v["status"] for v in status.values()} == {"skipped"}


def test_changed_config_is_refused(cfg):
    run = with_model(cfg, "r_hash", {"type": "test_uniform"})
    run_cv(run, seed=0)
    changed = with_model(cfg, "r_hash", {"type": "test_uniform", "params": {"alpha": 0.5}})
    with pytest.raises(RunChanged, match="config"):
        run_cv(changed, seed=0)
    status = run_cv(changed, seed=0, restart=True)  # --restart throws the old run away
    assert {v["status"] for v in status.values()} == {"success"}


def test_infeasible_model_is_marked_not_crashed(cfg):
    status = run_cv(with_model(cfg, "r_gpu", {"type": "test_needs_gpu"}), seed=0)
    assert {v["status"] for v in status.values()} == {"infeasible"}


def test_one_crashing_fold_does_not_stop_the_others(cfg):
    helpers.CrashOnce.calls = 0
    run = with_model(cfg, "r_crash", {"type": "test_crash_once"})
    status = run_cv(run, seed=0)
    assert status["fold_1"]["status"] == "error"
    assert "boom" in status["fold_1"]["reason"]
    assert (run_folder(run, 0) / "fold_1_error.txt").exists()
    assert sum(v["status"] == "success" for v in status.values()) == 4
    with pytest.raises(RuntimeError, match="not done"):
        evaluate_cv(run, seed=0)
    # resume only retrains the broken fold, then it can be scored
    status = run_cv(run, seed=0)
    assert status["fold_1"]["status"] == "success"
    assert evaluate_cv(run, seed=0)["n_rows"] > 0


def test_leakage_canary_catches_a_cheater(cfg, table):
    q = helpers.some_queries(table)
    with pytest.raises(LeakageError):
        check_no_peeking(helpers.Cheater(), table, q, seed=0)
    check_no_peeking(helpers.Uniform(), table, q, seed=0)  # a fair model passes

    status = run_cv(with_model(cfg, "r_cheat", {"type": "test_cheater"}), seed=0)
    assert all("LeakageError" in v["reason"] for v in status.values())
