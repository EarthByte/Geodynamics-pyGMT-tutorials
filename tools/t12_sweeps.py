#!/usr/bin/env python3
"""
The sweeps behind the tables that T12 quotes rather than runs.

T12 runs three models live. Its tables come from five sweeps of the same driver,
sixteen runs that together take about an hour and a half on two cores -- too
long for a notebook. This script is their record: it reruns every one, keeps the
numbers in `tools/t12_sweeps.json`, and prints the tables as the notebook shows
them.

    python3 tools/t12_sweeps.py                  # every sweep, two runs at a time
    python3 tools/t12_sweeps.py --only centre    # one sweep
    python3 tools/t12_sweeps.py --report         # tables from the saved numbers

All runs are 48 x 24 cells with the energy equation and the free surface on,
as in the notebook. Run it in the container.

    sweep    seeding                   steps   what it shows
    centre   one weak patch, 10 km       25    a centred seed imposes a narrow rift
    quiet    noise up to 0.3             60    noise below the weakening onset does nothing
    random   noise up to 1.0             60    distributed seeding selects no axis
    fast     noise up to 1.0, 1 cm/yr    60    a higher rate buys no finite strain
    far      noise up to 1.0, dt 6e-3    50    how much stretching the level sets carry
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.join(HERE, "gadopt_rift_case.py")
RECORD = os.path.join(HERE, "t12_sweeps.json")
COMMON = ["--nx", "48", "--ny", "24", "--thermal", "--free-surface"]

SWEEPS = {
    "centre": dict(crusts=(20, 30, 40, 50),
                   args=["--seed-mode", "centre", "--seed-km", "10", "--steps", "25"]),
    "quiet": dict(crusts=(20, 35, 50),
                  args=["--seed-mode", "random", "--seed-amp", "0.3", "--steps", "60"]),
    "random": dict(crusts=(20, 35, 50),
                   args=["--seed-mode", "random", "--seed-amp", "1.0", "--steps", "60"]),
    "fast": dict(crusts=(20, 35, 50),
                 args=["--seed-mode", "random", "--seed-amp", "1.0", "--steps", "60",
                       "--rate-cm-yr", "1.0"]),
    "far": dict(crusts=(20, 35, 50),
                args=["--seed-mode", "random", "--seed-amp", "1.0", "--steps", "50",
                      "--dt-max", "6e-3"]),
}


def centres(profile, floor=0.5):
    """Number of local maxima of a profile that stand above `floor`.

    The ends count: a profile that is highest at a side wall has a centre
    there, and that is the case that matters, because it means deformation has
    reached the edge of the box.
    """
    p = np.concatenate(([-np.inf], np.asarray(profile, float), [-np.inf]))
    rising = p[1:-1] > p[:-2]
    falling = p[1:-1] >= p[2:]
    return int(np.count_nonzero(rising & falling & (p[1:-1] > floor)))


def one(sweep, crust, args, workdir, steps=None):
    tag = f"{sweep}_{crust:.0f}"
    out = os.path.join(workdir, tag + ".npz")
    done = os.path.join(workdir, tag + ".json")
    if steps is None and os.path.exists(done):
        # An interrupted batch picks up where it stopped.
        print(f"  have {tag} from an earlier start", flush=True)
        return json.load(open(done))
    cmd = [sys.executable, DRIVER, *COMMON, "--crust-km", str(crust), *args,
           "--out", out]
    if steps is not None:
        cmd[cmd.index("--steps") + 1] = str(steps)
    # The driver finds geodynkit relative to where it is started; it is started
    # in the work directory here, so say where the repository is.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [os.path.dirname(HERE), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=workdir, env=env)
    result = None
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            result = json.loads(line[len("RESULT "):])
    if result is None:
        raise RuntimeError(f"{tag}: no result\n{p.stderr[-2000:]}")

    d = np.load(out)
    new = np.maximum(d["strain"] - d["strain_initial"], 0.0).sum(axis=0)
    profile = new / new.max() if new.max() > 0 else new
    topo = d["topography_km"]
    row = dict(
        sweep=sweep, crust_km=crust,
        steps_completed=result["steps_completed"],
        steps_requested=result["steps_requested"],
        stretch_percent=round(100 * result["steps_completed"] * result["dt_max"], 1),
        failure=result["failure"],
        w50=result["w50"],
        peak_strain=result["strain_max_final"],
        new_strain=result["strain_increment_total"],
        relief_km=round(float(topo.max() - topo.min()), 2),
        deepest_km=round(float(topo.min()), 1),
        wall_left=round(float(profile[0]), 3),
        wall_right=round(float(profile[-1]), 3),
        centres=centres(profile),
        level_set_excursion=result["level_set_excursion"],
        seconds=result["seconds"],
    )
    if steps is None:
        with open(done, "w") as fh:
            json.dump(row, fh)
    print(f"  done {tag}: {row['steps_completed']}/{row['steps_requested']} steps, "
          f"W50 {row['w50']}, peak {row['peak_strain']}, {row['seconds']:.0f} s",
          flush=True)
    return row


def table(rows, columns):
    head = "| " + " | ".join(name for name, _ in columns) + " |"
    rule = "|" + "---|" * len(columns)
    body = ["| " + " | ".join(fmt(r) for _, fmt in columns) + " |" for r in rows]
    return "\n".join([head, rule, *body])


def report(record):
    def pick(sweep):
        return sorted((r for r in record if r["sweep"] == sweep),
                      key=lambda r: r["crust_km"])

    crust = ("crust", lambda r: f"{r['crust_km']:.0f} km")
    w50 = ("W50", lambda r: f"{r['w50']:.3f}")
    peak = ("peak strain", lambda r: f"{r['peak_strain']:.2f}")
    relief = ("relief", lambda r: f"{r['relief_km']:.2f} km")
    walls = ("strain at the walls", lambda r: f"{r['wall_left']:.3f} / {r['wall_right']:.3f}")
    n = ("competing centres", lambda r: str(r["centres"]))

    if pick("centre"):
        print("\ncentre -- one weak patch at the axis, 25 steps\n")
        print(table(pick("centre"), [crust, w50, peak, relief, walls]))
    for name, title in (("quiet", "noise up to 0.3, 60 steps"),
                        ("random", "noise up to 1.0, 60 steps")):
        if pick(name):
            print(f"\n{name} -- {title}\n")
            print(table(pick(name), [crust, w50, peak, relief, n, walls]))
    if pick("fast") and pick("random"):
        slow = {r["crust_km"]: r for r in pick("random")}
        print("\nfast -- 1.0 cm/yr against 0.25 cm/yr, 60 steps each\n")
        print(table(pick("fast"), [
            crust,
            ("W50 at 0.25 cm/yr", lambda r: f"{slow[r['crust_km']]['w50']:.3f}"),
            ("at 1.0 cm/yr", lambda r: f"{r['w50']:.3f}"),
            ("peak at 0.25", lambda r: f"{slow[r['crust_km']]['peak_strain']:.2f}"),
            ("at 1.0", lambda r: f"{r['peak_strain']:.2f}"),
        ]))
    if pick("far"):
        print("\nfar -- timestep cap 6e-3, 50 steps requested (30% stretching)\n")
        print(table(pick("far"), [
            crust,
            ("stopped at", lambda r: ("step %d" % r["steps_completed"]
                                      if r["failure"] else "did not stop")),
            ("stretching reached", lambda r: f"{r['stretch_percent']:.1f}%"),
            ("deepest surface point", lambda r: f"{r['deepest_km']:.0f} km"),
        ]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", choices=list(SWEEPS), action="append",
                    help="run just this sweep (repeatable)")
    ap.add_argument("--jobs", type=int, default=2, help="runs at a time")
    ap.add_argument("--steps", type=int, default=None,
                    help="override the number of steps, to try the script out; "
                         "nothing is saved")
    ap.add_argument("--workdir", default=None,
                    help="where the model output goes (default: a temporary "
                         "directory). Each finished run leaves its numbers "
                         "there, and a restart with the same directory does "
                         "not repeat it")
    ap.add_argument("--report", action="store_true",
                    help="print the tables from the saved numbers and stop")
    args = ap.parse_args()

    record = json.load(open(RECORD)) if os.path.exists(RECORD) else []
    if args.report:
        report(record)
        return

    workdir = args.workdir or tempfile.mkdtemp(prefix="t12-sweeps-")
    os.makedirs(workdir, exist_ok=True)
    chosen = args.only or list(SWEEPS)
    # Longest first, so the two workers finish together.
    todo = sorted(((s, c) for s in chosen for c in SWEEPS[s]["crusts"]),
                  key=lambda sc: -int(SWEEPS[sc[0]]["args"][
                      SWEEPS[sc[0]]["args"].index("--steps") + 1]))
    print(f"{len(todo)} runs, {args.jobs} at a time, output in {workdir}", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(
            lambda sc: one(sc[0], float(sc[1]), SWEEPS[sc[0]]["args"], workdir,
                           args.steps), todo))

    if args.steps is None:
        kept = [r for r in record if r["sweep"] not in chosen]
        record = sorted(kept + rows, key=lambda r: (list(SWEEPS).index(r["sweep"]),
                                                    r["crust_km"]))
        with open(RECORD, "w") as fh:
            json.dump(record, fh, indent=1)
            fh.write("\n")
        print(f"saved {len(rows)} rows to {RECORD}")
        report(record)
    else:
        report(rows)


if __name__ == "__main__":
    main()
