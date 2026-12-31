"""
Run the models in `tools/` from a notebook, several of them side by side.

A model that needs Firedrake is a script with a command line: options go in,
and a file of fields, a record of the timesteps and one line of results come
out. That keeps the notebook's own kernel free of the finite-element machinery
and lets independent models run at the same time, one on each core, which for
models of this size makes better use of a laptop than dividing one model
between the cores (T08 measures it).

    run = launch("tools/gadopt_rift_case.py", "reference", nx=64, ny=32, steps=20)
    run.result["seconds"]          the line of results, as a dictionary
    run.fields["strain_rate"]      the final state, arrays on a regular grid
    run.steps[-1]["time"]          the record, one dictionary per timestep
    run.states[10]["strain_rate"]  the state after step 10, if it was kept

Models written in NumPy are functions of this library, and `workers` is what runs
several of those side by side.
"""

import json
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

__all__ = ["command_line", "launch", "launch_all", "workers"]

#: What the libraries under NumPy ask for the number of threads they may use.
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def command_line(options):
    """Options as a command line: ``dt_max=4e-3`` becomes ``--dt-max 0.004``.

    ``True`` gives the bare flag, ``False`` and ``None`` leave the option out,
    and a list gives its items one after another.
    """
    words = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if value is None or value is False:
            continue
        if value is True:
            words.append(flag)
        elif isinstance(value, (list, tuple)):
            words += [flag, *map(str, value)]
        else:
            words += [flag, str(value)]
    return words


def _still_good(script, command, log):
    """Whether ``log`` is of this very command, and younger than the code.

    A model may also have started from the state that another one left behind.
    So whatever arrays the command names have to be there, and no younger.
    """
    if not os.path.exists(log):
        return False
    with open(log, encoding="utf-8") as fh:
        if json.loads(fh.readline())["command"] != command:
            return False
    for file in (word for word in command[1:] if word.endswith(".npz")):
        if not os.path.exists(file) or os.path.getmtime(file) > os.path.getmtime(log):
            return False
    here, there = os.path.dirname(__file__), os.path.dirname(os.path.abspath(script))
    code = [os.path.join(d, f) for d in (here, there) for f in os.listdir(d)
            if f.endswith(".py")]
    return all(os.path.getmtime(f) < os.path.getmtime(log) for f in code)


def launch(script, name, folder="runs", reuse=None, **options):
    """Run one model and return its results, its fields and its record.

    The fields go to ``folder/name.npz``, the record to ``folder/name.json`` and
    what the script printed to ``folder/name.log``. A script that does not get
    as far as its line of results raises, with the end of what it had to say.

    With ``reuse=True`` a model that has been run before, with the same options
    and unchanged code, is read back instead of run again. That helps while
    working on a figure or after restarting a kernel. Setting GEODYN_REUSE=1 in
    the environment does it for every model.
    """
    os.makedirs(folder, exist_ok=True)
    out, history, log = (os.path.join(folder, name + ext)
                         for ext in (".npz", ".json", ".log"))
    command = [script, *command_line(options), "--out", out, "--history", history]
    if reuse is None:
        reuse = os.environ.get("GEODYN_REUSE") == "1"
    if reuse and _still_good(script, command, log):
        with open(log, encoding="utf-8") as fh:
            printed = fh.read()
    else:
        done = subprocess.run([sys.executable, *command], capture_output=True, text=True)
        printed = json.dumps(dict(command=command)) + "\n" + done.stdout
        if "\nRESULT " not in printed:
            raise RuntimeError(f"{name}: no result from {' '.join(command)}\n"
                               f"{done.stderr[-1500:]}")
        with open(log, "w", encoding="utf-8") as fh:
            fh.write(printed)
    line = next(l for l in printed.splitlines() if l.startswith("RESULT "))
    fields, states = {}, {}
    if os.path.exists(out):
        for key, array in np.load(out).items():
            step, _, field = key.partition("_")
            if step.startswith("step") and step[4:].isdigit():
                states.setdefault(int(step[4:]), {})[field] = array
            else:
                fields[key] = array
    steps, extra = [], {}
    if os.path.exists(history):
        with open(history, encoding="utf-8") as fh:
            record = json.load(fh)
        steps = record if isinstance(record, list) else record.pop("steps")
        extra = {} if isinstance(record, list) else record
    return SimpleNamespace(name=name, result=json.loads(line[len("RESULT "):]),
                           fields=fields, states=states, steps=steps, **extra)


def launch_all(script, cases, jobs=None, reuse=None, **shared):
    """Run several models side by side. Returns a dictionary, in the same order.

    ``cases`` maps the name of each model to its options, and ``shared`` holds
    the options all of them have. ``jobs`` is how many run at a time: by
    default one per core, and four at most, since each needs up to a gigabyte
    of memory. ``reuse`` is as for `launch`.
    """
    jobs = jobs or min(4, os.cpu_count() or 1)
    with ThreadPoolExecutor(jobs) as pool:
        waiting = {name: pool.submit(launch, script, name, reuse=reuse,
                                     **{**shared, **options})
                   for name, options in cases.items()}
        return {name: run.result() for name, run in waiting.items()}


@contextmanager
def workers(jobs=None):
    """A pool of processes for calculations in NumPy that take seconds or more.

        with workers() as pool:
            runs = [pool.submit(sandbox.experiment, 20.0, base=b) for b in (5, 10, 15)]
            runs = [run.result() for run in runs]

    There is one process per core, and eight at most, unless ``jobs`` says
    otherwise. The linear algebra under NumPy would like to use every core itself,
    and when several processes do that at once their threads keep each other
    waiting until seconds have become hours. So each worker is told to use one
    thread. A worker reads that while it starts, and for this reason it is a new
    interpreter and not a copy of this one. The functions that it is given have
    to come from a module: it does not know what the notebook has defined.
    """
    before = {name: os.environ.get(name) for name in THREADS}
    os.environ.update(dict.fromkeys(THREADS, "1"))
    try:
        with ProcessPoolExecutor(jobs or min(8, os.cpu_count() or 1),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            yield pool
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
