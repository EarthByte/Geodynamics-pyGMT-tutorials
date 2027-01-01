"""A basin that sinks because its plate cools."""

import sys
sys.path.insert(0, "..")              # the folder of geodynkit

import matplotlib.pyplot as plt
import numpy as np
from geodynkit import plotting
from geodynkit.diffusion import solve_1d_implicit

BETA = 2.0                            # how many times as long
DEPTH = 125e3                         # thickness of a plate, m
T_BASE = 1333.0                       # temperature below it, °C
END = 200.0                           # how long it cools, Myr

KAPPA, ALPHA = 1e-6, 3.28e-5          # m²/s and 1/K
ROCK, WATER = 3330.0, 1000.0          # densities, kg/m³
MYR = 3.156e13                        # a million years, s

# %%
def basin(beta, cells=100, step=1.0):
    """How far (m) the floor has sunk after each step."""
    z = np.linspace(0, DEPTH, cells + 1)
    T = T_BASE * np.minimum(beta * z / DEPTH, 1)
    T = solve_1d_implicit(T, KAPPA, z[1], step * MYR,
                          round(END / step))
    lost = (T[0] - T).sum(axis=1) * z[1]
    return ALPHA * lost * ROCK / (ROCK - WATER)

# %%
def exact(beta, t):
    """The same from the formula of McKenzie (1978)."""
    n = np.arange(1, 999, 2)[:, None]
    tau = DEPTH**2 / (np.pi**2 * KAPPA * MYR)
    wave = 4 * beta * np.sin(n * np.pi / beta) / (n * np.pi)**3
    lost = DEPTH * T_BASE * wave * (1 - np.exp(-n**2 * t / tau))
    return ALPHA * lost.sum(axis=0) * ROCK / (ROCK - WATER)


print(f"not stretched at all: {basin(1.0)[-1]:.0f} m")
for cells, step in ((25, 4.0), (50, 2.0), (100, 1.0), (200, 0.5)):
    t = np.arange(0, END + step, step)
    error = np.abs(basin(BETA, cells, step) - exact(BETA, t))
    print(f"{cells} cells: wrong by {error.max():.0f} m at most")

# %%
t = np.arange(0, END + 1)
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(t, basin(BETA) / 1e3, label="the model")
ax.plot(t[::20], exact(BETA, t[::20]) / 1e3, "o", label="McKenzie (1978)")
ax.set(xlabel="time since the stretching (Myr)", ylabel="depth (km)")
ax.invert_yaxis()
ax.legend(frameon=False)
plotting.finish(fig)
