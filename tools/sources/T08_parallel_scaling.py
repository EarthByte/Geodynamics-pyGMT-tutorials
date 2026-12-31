# %% [markdown]
# # T08 — Faster models: the solver first, the cores second
#
# **Part 2, research tools.**
#
# A laptop has several cores, and most of the models in this suite use one. Is that a
# waste? This notebook measures it. It takes the convecting box of T07, times the solution of
# the Stokes equations, and tries two ways of making it faster: a better algorithm, and
# more cores.
#
# The algorithm wins by a wide margin. The right solver saves a factor of ten and more, a
# second core about a factor of two at best, and on small models nothing. The cores are still
# good for something, but it is not the first thing that comes to mind.
#
# ## Learning objectives
#
# 1. Say what direct and iterative solvers do, and which of them suits a model in two or in
#    three dimensions.
# 2. Recognise when a matrix can be factorised once for a whole run.
# 3. Design a timing experiment that measures the solver and nothing else.
# 4. Predict from the number of unknowns whether MPI will help.
# 5. Use several cores for several models.
#
# ## Prerequisites and runtime
#
# * T07.
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container). Close other programs: they are measured too.
# * **Runtime: about 6 minutes** on two cores.

# %%
# === USER CONFIGURATION ===
SQUARES = (16, 32, 64, 128)     # cells a side of the box in two dimensions ...
CUBES = (4, 6, 8, 10, 12)       # ... and in three
SECONDS = 1.0                   # each configuration is timed for this long, five steps at least
MOST = 4                        # processes to try at most, if there are as many cores

# %%
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib.pyplot as plt
import psutil

sys.path.insert(0, "..")
from geodynkit import plotting

DRIVER = os.path.join("..", "tools", "gadopt_scaling_case.py")
# Cores, not threads: two threads of one core share the part of it that calculates.
CORES = min(psutil.cpu_count(logical=False) or 1, len(os.sched_getaffinity(0)))
MANY = [n for n in (2, 4, 8) if n <= min(MOST, CORES)]
WAYS = {"direct": "direct", "iterative": "iterative", "once": "direct, factorised once"}
print(f"{CORES} cores")


def start(processes, **options):
    """Start the timing script on some processes."""
    command = ["mpiexec", "--allow-run-as-root", "-n", str(processes)] if processes > 1 else []
    command += [sys.executable, DRIVER, "--seconds", str(SECONDS)]
    for name, value in options.items():
        command += [f"--{name}", *map(str, value if isinstance(value, (tuple, list)) else [value])]
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish(process):
    """Wait for it, and return what it measured by grid and by way of solving."""
    out, err = process.communicate()
    for line in out.splitlines():
        if line.startswith("RESULT "):
            return {(r["nx"], r["stokes"]): r for r in json.loads(line[len("RESULT "):])}
    raise RuntimeError(f"no result:\n{err[-1500:]}")


# %% [markdown]
# ## 1. Three ways to solve the same equations
#
# Every timestep of a convection model ends in a system of linear equations, with one
# unknown for each velocity component and each pressure on the mesh. There are two families of
# methods for it.
#
# A **direct** solver factorises the matrix into two triangular ones, as you would by hand,
# and then substitutes twice. The factorisation costs nearly everything. An **iterative**
# solver never factorises. It improves a guess until the error is small enough, and how
# many rounds that takes depends on the problem. G-ADOPT uses a direct solver in two
# dimensions and an iterative one in three.
#
# The third way is a direct solver that notices something. If the viscosity is constant, the
# matrix is the same at every step. Only the right-hand side changes, with the temperature. So
# it can be factorised once, and all other steps only substitute. In G-ADOPT that takes one
# argument:
#
# ```python
# StokesSolver(z, approximation, T, solver_parameters="direct", constant_jacobian=True, ...)
# ```
#
# Timing needs some care. A model that runs until it is steady, as in T07, takes a different
# number of steps on different meshes, so `tools/gadopt_scaling_case.py` times single solves.
# The first two are left out, because they pay for things that happen once, such as the
# compilation of kernels. Of the others the script reports the fastest. They are all the same
# work, and another program on the machine can slow one down but not speed it up.

# %%
flat = finish(start(1, nx=SQUARES))
solid = finish(start(1, nx=CUBES, dim=3))


def exponent(rows, way):
    """How the time grows with the number of unknowns, over the three largest models."""
    last = [r for (_, w), r in rows.items() if w == way][-3:]
    return np.polyfit(np.log([r["unknowns"] for r in last]), np.log([r["seconds_stokes"] for r in last]), 1)[0]


fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.9), sharey=True)
for a, rows in zip(ax, (flat, solid)):
    for (way, label), mark in zip(WAYS.items(), ("o-", "s-", "^-")):
        r = [row for (_, w), row in rows.items() if w == way]
        a.loglog([q["unknowns"] for q in r], [q["seconds_stokes"] for q in r], mark, label=label)
    a.set_xlabel("unknowns")
    a.grid(alpha=0.3, which="both")
ax[0].set_ylabel("time for one Stokes solution (s)")
ax[0].legend(frameon=False, loc="upper left")
plotting.letter(ax, ["two dimensions", "three dimensions"])
plotting.finish(fig)

for name, rows in (("two dimensions", flat), ("three dimensions", solid)):
    print(f"\n{name}\n{'cells a side':>13} {'unknowns':>9} " + " ".join(f"{w:>10}" for w in WAYS) + "   (s)")
    for n in sorted({nx for nx, _ in rows}):
        print(f"{n:13d} {rows[n, 'direct']['unknowns']:9,d} "
              + " ".join(f"{rows[n, way]['seconds_stokes']:10.4f}" for way in WAYS))
    print(f"{'time grows with the unknowns to the power':>23} " + ", ".join(
        f"{exponent(rows, way):.1f} ({way})" for way in WAYS))
assert all(flat[n, "direct"]["seconds_stokes"] < flat[n, "iterative"]["seconds_stokes"] for n in SQUARES)
assert all(rows[n, "direct"]["seconds_stokes"] > 3 * rows[n, "once"]["seconds_stokes"]
           for rows in (flat, solid) for n, _ in rows)

# %% [markdown]
# In two dimensions the direct solver is the faster of the two at every size here. In three it
# starts out ahead and loses its lead between 30 000 and 50 000 unknowns, a box of only ten to
# twelve cells a side. The reason is geometry. A direct solver cuts the mesh in halves again and
# again and has to deal with the cuts. In a square they are lines, in a cube they are planes, and planes
# hold many more unknowns. For $N$ unknowns in all, the work grows as $N^{3/2}$ on a square
# (George, 1973) and as $N^2$ in a cube, once $N$ is large. The exponents above are on their
# way there. The memory grows as well, and that is what stops a direct solver in three
# dimensions in the end.
#
# **Factorising once beats both, on all but the smallest models by a factor of ten to fifty.** It
# works as long as the matrix does not change: with a constant viscosity, on a mesh that
# stays as it is. The mantle models of Part 4 do it this way. With a viscosity that depends on
# temperature or strain rate, as from T09 on, it is not an option.
#
# ## 2. One model on two cores, or two models on one each
#
# Now the cores. The usual way to use several of them is **MPI**. The mesh is cut into as
# many pieces as there are processes, each process looks after one piece, and they send each
# other what the neighbours need. The other way needs no parallel code at all: run several
# models side by side, one on each core.

# %%
split = {n: finish(start(n, nx=SQUARES)) for n in MANY}
beside = {}
for n in MANY:
    crowd = [start(1, nx=SQUARES) for _ in range(n)]
    crowd = [finish(p) for p in crowd]
    beside[n] = {key: np.mean([c[key]["seconds_stokes"] for c in crowd]) for key in flat}

gain = {}
for n in MANY:
    print(f"{n} cores: how many times faster than one core\n"
          f"{'':>22} {'one model divided':^32} {f'{n} models side by side':^32}\n"
          f"{'cells':>9} {'unknowns':>11}  " + 2 * (" ".join(f"{w:>10}" for w in WAYS) + "  "))
    for nx in SQUARES:
        line = f"{nx:>4}x{nx:<4} {flat[nx, 'direct']['unknowns']:>11,d}  "
        for how in ("divided", "beside"):
            for way in WAYS:
                one = flat[nx, way]["seconds_stokes"]
                many = split[n][nx, way]["seconds_stokes"] if how == "divided" else beside[n][nx, way] / n
                gain[n, how, nx, way] = one / many
                line += f"{one / many:10.2f} "
            line += " "
        print(line)
    print()

# %% [markdown]
# On the small meshes a second process brings next to nothing. The pieces are so small that
# the processes spend their time waiting for each other. As the model grows, so does the gain.
# The iterative solver gains most. If it gets more than the number of processes, that is no mistake:
# a piece can fit into the cache of its core where the whole model does not.
#
# Side by side, models of every size gain nearly the full number of cores. They have nothing to
# say to each other. What they share is the way to the memory, and with many cores that can
# become too narrow.
#
# ## 3. How many unknowns does a process need?
#
# The useful measure is the number of unknowns that each process is left with. The
# **efficiency** is the share of the added cores that you really get: the gain divided by the
# number of processes.

# %%
fig, a = plt.subplots(figsize=(4.9, 3.3))
for n, fill in zip(MANY, ("full", "none", "none")):
    for (way, label), (mark, colour) in zip(WAYS.items(), (("o", "C0"), ("s", "C1"), ("^", "C2"))):
        each = [flat[nx, way]["unknowns"] / n for nx in SQUARES]
        a.semilogx(each, [gain[n, "divided", nx, way] / n for nx in SQUARES], mark + "-", color=colour,
                   fillstyle=fill, label=f"{label}, {n} processes")
a.axhline(1.0, color="0.5", ls="--", lw=1)
a.axvline(5e4, color="0.5", ls=":", lw=1.2)
a.annotate("Firedrake's advice", (5e4, 0.08), xytext=(-4, 0), textcoords="offset points", ha="right",
           color="0.4")
most = max(gain[n, "divided", nx, way] / n for n in MANY for nx in SQUARES for way in WAYS)
a.set(xlabel="unknowns for each process", ylabel="efficiency", ylim=(0, 1.1 * max(1.0, most)))
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=min(2, len(MANY)))
a.grid(alpha=0.3, which="both")
plotting.finish(fig)

n, top = MANY[-1], SQUARES[-1]
s = gain[n, "divided", top, "direct"]
serial = (n / s - 1) / (n - 1)
print(f"direct solver, {top} by {top} cells: {s:.2f} times faster on {n} processes. If waiting cost nothing, "
      f"{100 * serial:.0f} % of the work\nwould be serial, and no number of cores could make it more than "
      f"{1 / serial:.1f} times faster")
assert gain[2, "divided", SQUARES[-1], "direct"] > gain[2, "divided", SQUARES[0], "direct"]
assert gain[2, "beside", SQUARES[0], "direct"] > gain[2, "divided", SQUARES[0], "direct"] + 0.2

# %% [markdown]
# The efficiency climbs with the size of the pieces. The authors of Firedrake advise at least
# 50 000 unknowns for each process (see their page on parallelism), and the measurements say
# why. With a tenth of that, much of the second core is wasted.
#
# The last line is **Amdahl's law** (1967). If a share $f$ of the work cannot be divided, $N$
# processes make a program faster by
#
# $$S = \frac{1}{f + (1 - f)/N},$$
#
# which never gets beyond $1/f$. In a direct solver such a share exists: the last cut through
# the mesh involves all processes at once.
#
# ## 4. In this order
#
# When a model takes too long, ask these questions, and in this order.
#
# 1. **Does it need the resolution?** In T06 two coarser runs and an extrapolation came closer
#    than the finest run.
# 2. **Is it the right solver?** That can be worth a factor of ten or more, on the machine
#    that you have.
# 3. **Is there more than one model to run?** A study usually has many: two viscosities, three
#    meshes, five temperatures. Run them side by side. `geodynkit.launch` does it for the
#    notebooks from T10 on, one model on each core.
# 4. **Is it one model with more than some 50 000 unknowns for each process?** Then use
#    `mpiexec`. The scripts in `tools/` all run under it.
#
# ## Extend this
#
# * On a machine with more cores, raise `MOST`. Where does the efficiency fall below one half? Do
#   four models side by side still run as fast as two?
# * Hold the unknowns for each process fixed instead of the model: 64 by 64 cells on one
#   process, 90 by 90 on two, 128 by 128 on four. How does the time for one solution change?
#   This is *weak* scaling, and large machines are built for it.
# * How many cells a side can a cube have on your machine if a thousand steps may take ten
#   minutes and the matrix is factorised once? Extrapolate from the table before you try.
#
# **Next:** T09 turns to rock that yields. Its viscosity changes with every step, so
# the matrix cannot be kept.
#
# ## References
#
# Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale
# computing capabilities. *AFIPS Conference Proceedings*, 30, 483–485.
# https://doi.org/10.1145/1465482.1465560
#
# George, A. (1973). Nested dissection of a regular finite element mesh. *SIAM Journal on
# Numerical Analysis*, 10(2), 345–363. https://doi.org/10.1137/0710032
#
# Firedrake project (n.d.). *Parallelism in Firedrake*.
# https://www.firedrakeproject.org/parallelism.html
