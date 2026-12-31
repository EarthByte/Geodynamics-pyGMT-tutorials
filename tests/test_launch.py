"""The launcher the container notebooks use, tried on a script of three lines."""

import os

import pytest

from geodynkit.launch import THREADS, command_line, launch, launch_all, workers

SCRIPT = '''
import argparse, json, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--power", type=int, default=1); ap.add_argument("--quiet", action="store_true")
ap.add_argument("--out"); ap.add_argument("--history")
a = ap.parse_args()
if a.power < 0: raise ValueError("no negative powers here")
np.savez(a.out, x=np.arange(4.0) ** a.power, step12_vx_top=np.ones(2))
json.dump([dict(step=0, power=a.power)], open(a.history, "w"))
print("something else first"); print("RESULT " + json.dumps(dict(power=a.power, quiet=a.quiet)))
'''


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "model.py"
    path.write_text(SCRIPT, encoding="utf-8")
    return str(path)


def test_options_become_a_command_line():
    assert command_line(dict(dt_max=4e-3, free_surface=True, thermal=False, melt=None,
                             heat_production=(1e-6, 2.5e-7))) == [
        "--dt-max", "0.004", "--free-surface", "--heat-production", "1e-06", "2.5e-07"]


def test_a_run_returns_results_fields_and_record(script, tmp_path):
    run = launch(script, "square", folder=str(tmp_path / "runs"), power=2, quiet=True)
    assert run.result == dict(power=2, quiet=True)
    assert run.fields["x"].tolist() == [0.0, 1.0, 4.0, 9.0]
    assert run.steps == [dict(step=0, power=2)]
    assert list(run.fields) == ["x"] and run.states[12]["vx_top"].tolist() == [1.0, 1.0]


def test_several_runs_come_back_under_their_names(script, tmp_path):
    runs = launch_all(script, {f"p{n}": dict(power=n) for n in (3, 1, 2)}, jobs=2,
                      folder=str(tmp_path / "runs"), quiet=True)
    assert list(runs) == ["p3", "p1", "p2"]
    assert [r.result["power"] for r in runs.values()] == [3, 1, 2]
    assert all(r.result["quiet"] for r in runs.values())


def test_a_model_that_fails_says_why(script, tmp_path):
    with pytest.raises(RuntimeError, match="no negative powers here"):
        launch(script, "bad", folder=str(tmp_path / "runs"), power=-1)


def test_a_model_is_read_back_only_if_nothing_has_changed(script, tmp_path):
    folder = str(tmp_path / "runs")
    first = launch(script, "m", folder=folder, power=2)
    stamp = os.path.getmtime(tmp_path / "runs" / "m.log")
    again = launch(script, "m", folder=folder, reuse=True, power=2)
    assert os.path.getmtime(tmp_path / "runs" / "m.log") == stamp      # not run again
    assert again.result == first.result and again.steps == first.steps
    other = launch(script, "m", folder=folder, reuse=True, power=3)
    assert other.result["power"] == 3                                  # other options
    os.utime(script, (stamp + 100, stamp + 100))                       # newer code
    before = os.path.getmtime(tmp_path / "runs" / "m.log")
    os.utime(tmp_path / "runs" / "m.log", (before - 50, before - 50))
    launch(script, "m", folder=folder, reuse=True, power=3)
    assert os.path.getmtime(tmp_path / "runs" / "m.log") > before - 50


def test_a_model_runs_again_if_the_state_it_started_from_has_changed(tmp_path):
    script = tmp_path / "model.py"
    script.write_text(SCRIPT.replace('ap.add_argument("--out")', 'ap.add_argument("--out"); ap.add_argument("--start")'),
                      encoding="utf-8")
    state, log = tmp_path / "state.npz", tmp_path / "runs" / "m.log"
    state.write_bytes(b"what another model has left")
    os.utime(script, (1e9, 1e9)), os.utime(state, (1e9, 1e9))

    def again():
        """Whether the model is run once more when it is asked for again."""
        before = log.stat().st_mtime_ns
        launch(str(script), "m", folder=str(tmp_path / "runs"), reuse=True, start=str(state))
        return log.stat().st_mtime_ns != before

    launch(str(script), "m", folder=str(tmp_path / "runs"), start=str(state))
    assert not again()
    later = log.stat().st_mtime + 50
    os.utime(state, (later, later))
    assert again()
    os.utime(state, (1e9, 1e9))
    assert not again()
    (tmp_path / "runs" / "m.npz").unlink()
    assert again()


def test_workers_use_one_thread_each_and_leave_no_trace(monkeypatch):
    """Processes whose linear algebra all runs on all cores can keep each other waiting for hours."""
    monkeypatch.setenv(THREADS[0], "7")
    before = dict(os.environ)
    with workers(2) as pool:
        assert list(pool.map(os.getenv, THREADS)) == ["1"] * len(THREADS)
        assert pool.submit(os.getpid).result() != os.getpid()
    assert dict(os.environ) == before
