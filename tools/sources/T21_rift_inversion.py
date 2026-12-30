# %% [markdown]
# # T21 — Mountains on an old rift: heat says how hard, faults say where
#
# **Part 5, mountain belts.**
#
# Many mountains stand where a continent was once pulled apart. The Pyrenees were pushed up
# out of a rift that had stopped opening some ten million years before, and the High Atlas out
# of one that had been at rest for a hundred million. Why should a plate give way in the place
# where it gave way before?
#
# Two answers offer themselves. A rift is hot, and hot rock is weak. And a rift is broken, and
# broken rock is weak. To tell the two apart, this notebook stretches one plate and pushes it
# together again eight times: at once or after a hundred million years, with faults that have
# stayed weak or have healed, and with a rift valley that is empty or full of sediment. Every
# combination of the three is there, and that makes it possible to say what each of them does.
#
# ## Learning objectives
#
# 1. Follow the strength of a stretched plate while it cools, and find out how long it is the
#    weak spot.
# 2. Let one model start from the state in which another one ended.
# 3. Read three effects off eight models.
# 4. Work out the push, and the place that gives way, from a row of strength envelopes, and see where
#    that fails.
# 5. Say what the Pyrenees, the High Atlas, the Flinders Ranges and the Grand Canyon have kept of their rifts.
#
# ## Prerequisites and runtime
#
# * T10 (rifts and weak faults), T13 (the push) and T16 (the thermal clock).
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 5 minutes** on two cores, for ten model runs.

# %%
# === USER CONFIGURATION ===
CRUST_KM = 35.0
HEAT = (2.0e-6, 0.75e-6)          # heat production of upper and lower crust, W/m3: T16's column
WIDTH_KM = 200.0
NX, NY = 48, 24                   # cells across and down a box that is 100 km deep
MYR = 6.0                         # how long the walls move, first apart and then together
WAIT_MYR = 100.0                  # the long wait
LEVEL_KM = -1.0                   # rivers fill whatever lies deeper than this

# %%
import itertools
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import column as CO, launch, lithosphere as LI, plotting

DRIVER = os.path.join("..", "tools", "gadopt_orogen_case.py")
upper, lower, mantle = LI.scaled_column(CRUST_KM)
PLATE = (replace(upper, heat_production=HEAT[0]), replace(lower, heat_production=HEAT[1]), mantle)
YEAR = 86400 * 365.25
SPEED = 0.5e-2 / YEAR                 # 5 mm/yr from wall to wall
RATE = SPEED / (WIDTH_KM * 1e3)       # the mean strain rate that makes across the box
DAMPER = 3e21                         # Pa s, the regularisation of T10
BROKEN = 2.0                          # plastic strain: friction is down to a quarter from 1.5 on

# %% [markdown]
# ## 1. A stretched plate on the clock
#
# T16 doubled a crust and waited for it to warm up. Here the same clock runs the other way.
# Stretch a plate to $\beta$ times its length and every rock comes up with the heat it had.
# Asthenosphere follows from below, so the plate is hot and thin. Then it cools (McKenzie,
# 1978). Its strength envelope says at any time how hard it is to push.

# %%
def push_to_shorten(T, z, layers, strain=0.0):
    """Strength (MPa) at each depth z (m) and the push (TN/m) that it takes to shorten the column."""
    env = LI.strength_envelope(z / 1e3, strain_rate=RATE, column=layers, temperature=T, mode="shortening",
                               damper=DAMPER, plastic_strain=strain)
    return env["strength_MPa"], np.trapezoid(env["strength_MPa"], z) * 1e-6


clock = {}
for beta in (1.0, 1.2, 1.5, 2.0):
    h, layers = CO.incubate(PLATE, 1 / beta, 100.0, mantle="no root", n=400, dt_myr=0.5)
    c = clock[beta] = SimpleNamespace(z=h.z, T=h.T, layers=layers, time=h.time / CO.SECONDS_PER_MYR)
    c.sound, c.broken = (np.array([push_to_shorten(T, h.z, layers, e)[1] for T in h.T]) for e in (0.0, BROKEN))
plate = clock[1.0].sound[0]
print(f"the plate itself: Moho at {np.interp(35e3, clock[1.0].z, clock[1.0].T[0]) - 273:.0f} °C, "
      f"{plate:.0f} TN/m to shorten it")
for beta in (1.2, 1.5, 2.0):
    c = clock[beta]
    c.even = np.interp(plate, c.sound, c.time)
    print(f"stretched {beta:g} times: {c.sound[0]:4.1f} TN/m at first, {plate:.0f} again after {c.even:2.0f} Myr, "
          f"{c.sound[-1]:4.1f} after 100 Myr;   with weak faults {c.broken[0]:4.1f} and {c.broken[-1]:4.1f}")
assert all(12 < clock[b].even < 20 for b in (1.2, 1.5, 2.0))
assert all(clock[b].sound[-1] > 1.9 * plate and clock[b].broken[-1] < 0.6 * plate for b in (1.2, 1.5, 2.0))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
for beta, colour in ((1.2, "C0"), (1.5, "C1"), (2.0, "C3")):
    c = clock[beta]
    ax[0].plot(c.time, c.sound, colour, lw=1.8, label=f"stretched {beta:g} times")
    ax[0].plot(c.time, c.broken, colour, lw=1.8, ls="--")
ax[0].axhline(plate, color="0.4", lw=1)
ax[0].text(99, plate + 0.8, "the plate as it was", ha="right", va="bottom", fontsize=9)
ax[0].plot([], [], "0.4", lw=1.8, ls="--", label="with weak faults")
ax[0].set(xlabel="time since the stretching (Myr)", ylabel="push (TN/m)", xlim=(0, 100), ylim=(0, 65))
ax[0].legend(fontsize=9, frameon=False, loc="upper left")
c = clock[1.5]
before = push_to_shorten(clock[1.0].T[0], clock[1.0].z, clock[1.0].layers)[0]
ax[1].plot(before, clock[1.0].z / 1e3, "0.4", lw=1.4, label="the plate as it was")
for t, colour in ((0, "#b2182b"), (15, "#ef8a62"), (100, "#2166ac")):
    k = int(np.argmin(np.abs(c.time - t)))
    ax[1].plot(push_to_shorten(c.T[k], c.z, c.layers)[0], c.z / 1e3, color=colour, lw=1.8,
               label="just stretched" if t == 0 else f"{t} Myr later")
ax[1].axhline(CRUST_KM / 1.5, color="0.4", lw=0.8, ls="--")
ax[1].axhline(CRUST_KM, color="0.4", lw=0.8, ls=":")
ax[1].set(xlabel="strength when pushed (MPa)", ylabel="depth (km)", xlim=(0, None), ylim=(70, 0))
ax[1].legend(fontsize=9, frameon=False, loc="lower right", title="stretched 1.5 times")
for a in ax:
    a.grid(alpha=0.3)
plotting.letter(ax)
plotting.finish(fig)

# %% [markdown]
# A rift that has just formed is a weak spot. Stretched to one and a half times its length, the
# plate gives way for half of the push it took before. That lasts for some **fifteen million
# years**, however far the plate was stretched. Then the rift has caught up with the plate around
# it, and it goes on getting stronger. After a hundred million years it takes two and a half times
# as much. (The fifteen million years belong to this plate, whose crust makes a lot of heat. A
# colder one gives its rifts more time, as you can try below.)
#
# Panel (b) shows why. The dashed line is the Moho of the stretched plate and the dotted one the
# Moho of the plate as it was. Between the two there was weak lower crust, and now there is
# mantle. As long as it is hot that makes no difference. Once it is cold, nothing in the plate
# is stronger. There is also less crust left to make heat, so the rift ends up
# colder than its surroundings.
#
# Weak faults change the picture (dashed curves). They cost the plate more strength than all of
# the cooling brings back. A broken rift is weaker than a sound plate at any age.
#
# So the clock makes two predictions. If a rift is pushed at once it should give way whatever
# has become of its faults. If it is pushed late, everything should depend on them.
#
# ## 2. One plate, two rifts
#
# Now in two dimensions, with the driver of T13. The walls move apart for six million years, 30 km in
# all, and a weak patch in the middle says where the rift is to open. In one of the two
# models the valley stays empty. In the other one rivers fill it with sediment whenever it
# is deeper than a kilometre (`--fill-to-km`). The sediment is rock of the upper crust in every respect.
#
# Both keep the state in which they end (`--save-state`): the layers, the temperature,
# the height of the surface, and how badly the rocks have been broken. The eight models of the next section
# start from there.

# %%
os.makedirs("runs", exist_ok=True)
SHARED = dict(base="open", width_km=WIDTH_KM, crust_km=CRUST_KM, heat_production=list(HEAT), nx=NX, ny=NY,
              dt_max=4e-3, steps=200, time_myr=MYR, max_iters=200)
VALLEY, WAIT, FAULTS = ("empty", "filled"), (0.0, WAIT_MYR), ("weak", "healed")
rifts = launch.launch_all(DRIVER, {
    f"T21 {valley}": dict(save_state=os.path.join("runs", f"T21_{valley}_state.npz"),
                          fill_to_km=LEVEL_KM if valley == "filled" else None)
    for valley in VALLEY
}, mode="extension", **SHARED)
rifts = {valley: rifts[f"T21 {valley}"] for valley in VALLEY}
for valley, r in rifts.items():
    f = r.fields
    crust = f["moho_km"] + f["topography_km"]
    middle = crust.size // 2
    print(f"{valley:>6}: the valley is {-f['topography_km'].min():.1f} km deep; crust in the middle {crust[middle]:.0f} km, "
          f"at the walls {crust[0]:.0f} km"
          + (f"; {r.steps[-1]['deposited_km2']:.0f} km2 of sediment" if valley == "filled" else ""))
assert all(r.result["failure"] is None and r.result["steps_not_converged"] == 0 for r in rifts.values())

# %% [markdown]
# ## 3. Eight ways to push it together
#
# Each model takes over one of the two rifts (`--start`), lets it conduct heat
# for as long as it is told (`--wait-myr`), makes the broken rock as good as new if that is asked for
# (`--heal`), and then moves the walls together for six million years, by the same 30 km.

# %%
cases = list(itertools.product(VALLEY, WAIT, FAULTS))
names = {case: f"T21 {case[0]} {case[1]:.0f} {case[2]}" for case in cases}
runs = launch.launch_all(DRIVER, {
    names[case]: dict(start=os.path.join("runs", f"T21_{case[0]}_state.npz"), wait_myr=case[1], heal=case[2] == "healed")
    for case in cases
}, mode="shortening", keep=[1], **SHARED)
runs = {case: runs[names[case]] for case in cases}
assert all(r.result["failure"] is None and r.result["steps_not_converged"] == 0 for r in runs.values())


def say(case):
    valley, wait, faults = case
    return f"{valley}, {'at once' if wait == 0 else f'after {wait:.0f} Myr'}, {faults} faults".replace(
        "healed faults", "healed")


# %% [markdown]
# This is how the push finds the plate. The white line is the Moho and the black one the 640 °C
# isotherm. Mantle that is colder than that breaks before it flows, and nothing in the plate is
# stronger. It fills the room between the two lines.

# %%
x, depth = (runs[cases[0]].fields[k] for k in ("x_km", "depth_km"))
shallow = depth <= 60
before = [(valley, wait) for valley in VALLEY for wait in WAIT]
found = [runs[valley, wait, "healed"].fields for valley, wait in before]
warmth = [f["start_temperature"][shallow] - 273.0 for f in found]


def strong_mantle(fig, i):
    """The Moho, and the isotherm down to which mantle breaks before it flows."""
    fig.grdcontour(plotting.to_grid(warmth[i], x, depth[shallow]), levels=[640.0], pen="1.2p,black")
    fig.plot(x=x, y=found[i]["start_moho_km"], pen="1p,white")


fig = plotting.field_stack(
    warmth, x, depth[shallow],
    stamps=[f"{letter}  {valley}, {'just stretched' if wait == 0 else f'{wait:.0f} Myr later'}"
            for letter, (valley, wait) in zip("abcd", before)],
    kind="temperature", series=[0, 1000, 20], each=strong_mantle, across=2, label="temperature", unit="@.C",
    width_cm=17.0)
fig.show()

middle = x.size // 2
strong = {}
for case, T, f in zip(before, warmth, found):
    strong[case] = [np.interp(640.0, T[:, k], depth[shallow]) - f["start_moho_km"][k] for k in (middle, 0)]
    print(f"{case[0]:>6} after {case[1]:3.0f} Myr: {strong[case][0]:4.1f} km of strong mantle in the middle, "
          f"{strong[case][1]:3.1f} km at the walls")
assert strong["empty", 0.0][0] < 3 and strong["empty", WAIT_MYR][0] > 1.8 * strong["empty", WAIT_MYR][1]
assert strong["filled", WAIT_MYR][0] < strong["empty", WAIT_MYR][0]

# %% [markdown]
# In a plate that has just been stretched there is next to none of it. After a hundred million years
# there are 11 km under the empty valley and 5 km at the walls, and the old rift has become the
# strongest place in the plate. Under the full valley the crust is thicker and makes more heat, and 9 km
# of the mantle are strong.
#
# And this is what the push has made of the plate by its last step, with weak faults on the left and
# healed ones on the right.

# %%
def moho(fig, i):
    """The Moho when the push begins, dashed, and when it ends."""
    f = runs[cases[i]].fields
    fig.plot(x=x, y=f["start_moho_km"], pen="0.7p,white,3_2:0p")
    fig.plot(x=x, y=f["moho_km"], pen="1p,white")


fig = plotting.field_stack(
    [np.log10(runs[case].fields["strain_rate"][shallow]) for case in cases], x, depth[shallow],
    stamps=[f"{letter}  {say(case)}" for letter, case in zip("abcdefgh", cases)],
    kind="strain_rate", series=[-16.5, -14.3, 0.05], each=moho, across=2,
    label="log@-10@- strain rate", unit="1/s", width_cm=17.0)
fig.show()

# %% [markdown]
# The dashed line is the Moho as it was when the walls began to close, high under the rift, and the
# full line the Moho at the end.
#
# In all four models on the left the rift has become a mountain belt. The crust is thickest there
# now, and the shear zones that let the valley down carry it up again. The four models on the
# right have no belt in the middle. Three of them thicken more or less evenly from wall to wall.
# In the fourth, (d), the old rift has hardly changed. It stands like a wedge of cold mantle in the
# plate, and the crust on both sides of it takes nearly all of the shortening.
#
# ## 4. Where: three effects from eight models
#
# To put a number on it, take the crust that the push has added and see how much of it lies within
# 30 km of the old axis. Spread evenly, that would be 30 %.

# %%
AXIS = 0.5 * (x[0] + x[-1])
near = np.abs(x - AXIS) <= 30.0


def share(run):
    """How much of the thickening of the crust lies within 30 km of the old axis."""
    f = run.fields
    gain = (f["topography_km"] + f["moho_km"]) - (f["start_topography_km"] + f["start_moho_km"])
    return np.trapezoid(gain[near], x[near]) / np.trapezoid(gain, x)


def effects(value):
    """What each factor does on average, and what two of them do together (percent of `value`'s unit)."""
    sign = np.array([[2 * (a == "filled") - 1, 2 * (b > 0) - 1, 2 * (c == "healed") - 1] for a, b, c in cases])
    y = np.array([value[case] for case in cases])
    main = {name: (sign[:, k] * y).sum() / 4 for k, name in enumerate(("sediment", "waiting", "healing"))}
    pairs = {f"{a} and {b}": (sign[:, i] * sign[:, j] * y).sum() / 4
             for (i, a), (j, b) in itertools.combinations(enumerate(main), 2)}
    return main, pairs


where = {case: 100 * share(run) for case, run in runs.items()}
push = {case: run.steps[0]["force_tn_m"] for case, run in runs.items()}
last = {case: run.steps[-1]["force_tn_m"] for case, run in runs.items()}
print(f"{'':>34} {'in the old rift':>16} {'push, first and last step':>27}")
for case in cases:
    print(f"{say(case):>34} {where[case]:14.0f} % {push[case]:15.1f} {last[case]:6.1f} TN/m")

(place, place_2), (force, force_2) = effects(where), effects(push)
print(f"\n{'on average':>34} {'share':>16} {'push':>17}")
for name in place:
    print(f"{name:>34} {place[name]:+14.0f} % {force[name]:+15.1f} TN/m")
for name in place_2:
    print(f"{name:>34} {place_2[name]:+14.0f} % {force_2[name]:+15.1f} TN/m")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
for a, value, name in ((ax[0], where, "shortening taken up in the old rift (%)"), (ax[1], push, "push at the start (TN/m)")):
    for valley, faults in itertools.product(VALLEY, FAULTS):
        a.plot([0, 1], [value[valley, wait, faults] for wait in WAIT], "o-" if valley == "empty" else "s--",
               color="C3" if faults == "weak" else "C0", lw=1.8, ms=7, mfc="white" if valley == "empty" else None,
               label=f"{faults if faults == 'healed' else 'weak faults'}, {valley}")
    a.set(ylabel=name, xlim=(-0.25, 1.25), ylim=(0, None))
    a.set_xticks([0, 1], ["at once", f"after {WAIT_MYR:.0f} Myr"])
    a.grid(alpha=0.3)
ax[0].axhline(30, color="0.4", lw=1, ls=":")
ax[0].text(1.23, 31, "spread evenly", ha="right", va="bottom", fontsize=9)
ax[0].set(ylim=(0, 100))
ax[1].legend(fontsize=9, frameon=False, loc="upper left")
ax[1].set(ylim=(0, 55))
plotting.letter(ax)
plotting.finish(fig)

# %% [markdown]
# Two panels, two answers. In (a) the red lines run far above the blue ones, and they hardly rise or
# fall. Here the faults decide. Healing takes 48 points off the share of the old rift, five times
# as much as the wait or the sediment moves it. In (b) all four lines go up together, and there the
# wait decides. It adds 20 TN/m, and the other two change the push by 2 at most. **Heat says how
# hard a plate is to push, and faults say where it gives way.**
#
# The second half of the table is for what two factors do together that neither of them does alone,
# and that is where the sediment has its say. An empty rift that has healed and gone cold takes up
# 4 % of the shortening. A full one takes up 28 %, close to an even share. The clock of section 1
# ran for an empty rift. Sediment puts back the crust that the stretching took away, and with
# it weak rock and the heat that it makes. The hard block in the middle of the plate never forms.
#
# One prediction of the clock has failed. A rift that is pushed at once should have given way even
# with its faults healed, but (b) and (f) take up no more in the old rift than anywhere else. So how
# good are strength envelopes at this?
#
# ## 5. A row of envelopes
#
# Envelopes can do more than tell the time. Cut the plate into upright columns, and give each of
# them an envelope of its own, from the temperature, the layers and the broken rock with which a
# model began its push. All columns carry the same push, because nothing holds the plate from
# below. And together they have to shorten as fast as the walls approach each other. That is enough
# to work out the push and the share of each column (`LI.columns_in_a_row`). England & McKenzie
# (1982) described whole continents in this way.

# %%
def taken_up(run, step=None, down_to_km=CRUST_KM):
    """Share of the shortening within 30 km of the old axis at one step (the last, if none is given)."""
    f = run.fields if step is None else run.states[step]
    v = f["vx"][depth <= down_to_km].mean(axis=0)
    left, right = np.interp([AXIS - 30.0, AXIS + 30.0], x, v)
    return 100 * (left - right) / (v[0] - v[-1])


row_push, row_share, model_share = {}, {}, {}
print(f"{'':>34} {'push (TN/m)':^16} {'in the old rift (%)':^24}")
print(f"{'':>34} {'row':>7} {'model':>8} {'row':>8} {'crust':>7} {'plate':>7}")
for case, run in runs.items():
    f = run.fields
    N, rate = LI.columns_in_a_row(x, depth, f["start_temperature"], f["start_upper_km"], f["start_moho_km"], SPEED,
                                  PLATE, height_km=f["start_topography_km"], plastic_strain=f["start_strain"],
                                  damper=DAMPER)
    row_push[case], row_share[case] = N / 1e12, 100 * np.trapezoid(rate[near], x[near]) / np.trapezoid(rate, x)
    model_share[case] = taken_up(run, 1)
    print(f"{say(case):>34} {row_push[case]:7.1f} {push[case]:8.1f} {row_share[case]:8.0f} {model_share[case]:7.0f} "
          f"{taken_up(run, 1, 100.0):7.0f}")
assert all(0.99 < row_push[case] / push[case] < 1.3 for case in cases)
for name, value in (("row", row_share), ("model", model_share)):
    print(f"on average, {name:>5}: waiting {effects(value)[0]['waiting']:+.0f} points, "
          f"healing {effects(value)[0]['healing']:+.0f}")

fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.7))
for a, guess, model, top, what in ((ax[0], row_push, push, 42, "push (TN/m)"),
                                   (ax[1], row_share, model_share, 100, "share of the old rift (%)")):
    a.plot([0, top], [0, top], "0.6", lw=1)
    for case in cases:
        valley, wait, faults = case
        colour = "C3" if faults == "weak" else "C0"
        a.plot(guess[case], model[case], "o" if valley == "empty" else "s", ms=9, color=colour,
               mfc=colour if wait else "white", mew=1.6)
    a.set(xlabel=f"{what}, row of columns", ylabel=f"{what}, model at its first step", xlim=(0, top), ylim=(0, top),
          aspect="equal")
    a.grid(alpha=0.3)
for marker, colour, face, name in (("o", "C3", "C3", "weak faults"), ("o", "C0", "C0", "healed"),
                                   ("o", "0.3", "white", "at once"), ("o", "0.3", "0.3", "after 100 Myr"),
                                   ("s", "0.3", "0.3", "filled")):
    ax[0].plot([], [], marker, color=colour, mfc=face, mew=1.6, ms=8, label=name)
ax[0].legend(fontsize=9, frameon=False, loc="upper left")
plotting.letter(ax)
plotting.finish(fig)

# %% [markdown]
# The push is right to within 30 %, and it is never too small. That is no accident. Upright
# columns have only one way of getting shorter, and a model that is free to look finds a cheaper one.
#
# The place is another matter. Five of the eight shares are right to within ten points. The other
# three say where upright columns go wrong. Filled rifts with weak faults (red squares) get twenty
# to thirty points too little from them. The hot rift whose faults have healed (open blue circle) gets
# twenty too much. The columns **think too much of heat and too little of faults**. In the row a
# hundred million years cost the old rift 31 points and healing 22. In the models it is 21 and 39.
#
# Faults dip, and columns stand upright. Each column is cut by a fault at another depth and is weak
# only there, while the model slides along the whole of it.
#
# The crust can also give way in one place and the mantle in another. The last column of the table is
# for the whole plate, from the surface down to 100 km. After a hundred million years with weak faults,
# half of the shortening of the crust or more goes into the old rift, but only a quarter of that of the plate.
# The mantle is shortened farther out, and the crust slides over it to where the faults are.
#
# And the hot rift is short of time. It does start out ahead, with 40 % of the shortening against an
# even share of 30. But the push takes six of its fifteen million years.

# %%
run = runs["empty", 0.0, "healed"]
print(f"hot and healed: {taken_up(run, 1):.0f} % of the shortening in the old rift at the first step, "
      f"{taken_up(run):.0f} % at the last")
assert taken_up(run, 1) > 35 and taken_up(run) < 25

# %% [markdown]
# As it cools and its crust thickens the shortening moves out of it, and in the end it has had
# no more than its share.
#
# ## 6. A blanket of sediment
#
# There is a way for heat to have its say in the place as well. The sediment in the eight models was
# rock of the upper crust. Mud and shale conduct heat only about half as well. A thick layer of
# them is a blanket, and what lies under it stays warm for as long as the blanket is there. In
# the end the plate comes into balance, and how strong it is then can be worked out for any amount of sediment.

# %%
def buried(sediment_km, conductivity, stretched=1.5):
    """A stretched plate in balance under sediment: temperature at the Moho (°C) and push (TN/m)."""
    thin = [replace(layer, thickness_km=layer.thickness_km / stretched) for layer in PLATE[:2]]
    moho_km = sediment_km + CRUST_KM / stretched
    sediment = replace(upper, name="sediment", thickness_km=sediment_km, density=2400.0,
                       conductivity=conductivity, heat_production=1.0e-6)
    layers = (sediment, *thin, replace(mantle, thickness_km=100.0 - moho_km))
    z = CO.cell_centres(100.0, 1000)
    T = CO.steady_geotherm(z, layers)
    return np.interp(moho_km * 1e3, z, T) - 273.0, push_to_shorten(T, z, layers)[1]


thick = np.linspace(0.05, 10.0, 41)
under = {k: np.array([buried(s, k) for s in thick]) for k in (2.5, 1.5)}
even = np.interp(-plate, -under[1.5][:, 1], thick)
warmer = (under[1.5][-1, 0] - under[1.5][0, 0]) / (thick[-1] - thick[0])
print(f"under a blanket that conducts 1.5 W/m/K: {warmer:.0f} °C more at the Moho for every kilometre, as weak as the plate "
      f"under {even:.0f} km, {under[1.5][-1, 1]:.0f} TN/m under 10 km")
assert 5 < even < 7 and 28 < warmer < 38 and under[1.5][-1, 1] < 0.3 * plate

fig, a = plt.subplots(figsize=(7.0, 4.2))
a.plot(thick, under[2.5][:, 1], "0.4", lw=1.8, label="sediment that conducts like the crust, 2.5 W/m/K")
a.plot(thick, under[1.5][:, 1], "C1", lw=1.8, label="mud and shale, 1.5 W/m/K")
a.axhline(plate, color="0.4", lw=1, ls=":")
a.text(0.15, plate - 1.2, "the plate as it was", va="top", fontsize=9)
a.set(xlabel="sediment on the old rift (km)", ylabel="push (TN/m)", xlim=(0, 10), ylim=(0, 72))
a.grid(alpha=0.3)
a.legend(fontsize=9, frameon=False, loc="upper right")
plotting.finish(fig)

# %% [markdown]
# Under six kilometres of mud and shale an old rift is no stronger than the plate around it, and
# under ten it is nearly five times weaker. It is a weak spot then without any weak faults, and not for
# fifteen million years but for good. Sandiford et al. (1998) worked this out for the Flinders Ranges
# in South Australia, and found 25 to 30 °C more at the Moho for every kilometre of sediment.
#
# ## 7. What mountains have kept of their rifts
#
# | | the rift opened | it was pushed | what the rocks say |
# |---|---|---|---|
# | Pyrenees | until some 94 million years ago | from 83 million years ago | The basins were still hot when the push came, and took up the first shortening (Vacherat et al., 2016). |
# | High Atlas | in the Triassic and Jurassic | since the Late Cretaceous, and most of all in the Cenozoic | The mountains stand on the rift, and its faults led the way (Leprêtre et al., 2018). South of Marrakech, though, only a few of them moved again. Others stood fast, and new thrusts formed beside them (Domènech et al., 2015). |
# | Flinders Ranges | in the Neoproterozoic | 514 to 490 million years ago (Foden et al., 2006) | Old normal faults took up much of it (Paul et al., 1999). The rocks are deformed most where the sediment is thickest (Sandiford et al., 1998). |
# | Grand Canyon | around 1100 and 750 million years ago | some 70 million years ago | Folds in the cover follow normal faults below that are more than 600 million years older (Marshak et al., 2000; Timmons et al., 2001). |
#
# Everything that helped in this notebook is in the table. The Pyrenees stand at the left end of the
# clock. In the Flinders Ranges the blanket has left its mark. And the Grand Canyon shows how long
# faults remember. No heat was left of its rifts, and still their faults were the first to give way.
#
# The High Atlas has some of each. Its rift was a hundred million years old, so by the clock it
# should have stood like the block in panel (d), and in places it did. That there are mountains on
# it at all is owed to those of its faults that had not healed, and to warmth. Leprêtre and his
# colleagues find that warmth in the blanket of sediment, and in a plate that has become thinner since.
#
# Others have pushed model rifts together and found the same helpers. In the models of Buiter et al.
# (2009) shortening goes into the rift if it comes soon, if the shear zones have stayed weak, or
# if the sediment is weak and keeps the heat in. Ibrahim & Rey (2026) let their rifts rest for a while.
# The narrow ones, on faults that stay weak, turned into much the same belts with a pause as without,
# like panels (a) and (c). For the wide, hot ones the pause made another kind of mountains. A
# warning comes from Vasey et al. (2024), who got the same kind of belt out of quite different
# rifts. A belt does not tell by itself what kind of rift it was.
#
# ## What this leaves out
#
# * **The sag.** A rift that cools becomes heavier and goes down, and rivers go on filling it. That is
#   how it gets a good part of its blanket. In these models density depends on the kind of rock
#   alone, and the sediment stops when the stretching does.
# * **Healing by degrees.** Faults heal as minerals grow in their cracks, and some never do because they
#   are made of clay. Weak and healed are the two ends of that.
# * **The rest of the continent.** The box is 200 km wide. Where the rift does not give way, its walls
#   stand for everything beyond, and the roots at both ends of panel (d) are there because the box
#   ends there.
#
# On a mesh one and a half times as fine the push changes by 6 % at most. The healed rifts keep their
# share to within two points, and those with weak faults gain four to seven.
#
# ## Extend this
#
# * Run section 1 with the crust of T13, which makes half as much heat (`HEAT = (1.0e-6, 0.25e-6)`, and leave
#   out the `assert`). How long do its rifts stay weak? Is it the rift that has changed, or the plate around it?
# * Push the empty, healed rift after 15 and after 30 million years. What has become of its share by the time
#   the clock says that it has caught up?
# * Fill the valley to the brim (`LEVEL_KM = 0`). How hard is the healed rift to push after 100 Myr then, and
#   why does the wait do nothing any more?
# * Give the plate more room (`WIDTH_KM = 300`, `NX = 72`), which makes an even share 20 %. Is the rift of
#   panel (d) still left alone, and what has become of the roots at the walls?
#
# **Next:** T22 leaves the mountains for the mantle, and slices for boxes.
#
# ## References
#
# Buiter, S. J. H., Pfiffner, O. A., & Beaumont, C. (2009). Inversion of extensional sedimentary basins: A
# numerical evaluation of the localisation of shortening. *Earth and Planetary Science Letters*, 288(3–4),
# 492–504. https://doi.org/10.1016/j.epsl.2009.10.011
#
# Domènech, M., Teixell, A., Babault, J., & Arboleya, M.-L. (2015). The inverted Triassic rift of the
# Marrakech High Atlas: A reappraisal of basin geometries and faulting histories. *Tectonophysics*, 663,
# 177–191. https://doi.org/10.1016/j.tecto.2015.03.017
#
# England, P., & McKenzie, D. (1982). A thin viscous sheet model for continental deformation. *Geophysical
# Journal of the Royal Astronomical Society*, 70(2), 295–321. https://doi.org/10.1111/j.1365-246X.1982.tb04969.x
#
# Foden, J., Elburg, M. A., Dougherty-Page, J., & Burtt, A. (2006). The timing and duration of the Delamerian
# Orogeny: Correlation with the Ross Orogen and implications for Gondwana assembly. *The Journal of Geology*,
# 114(2), 189–210. https://doi.org/10.1086/499570
#
# Ibrahim, Y., & Rey, P. (2026). From wide rifts to orogens: A new perspective for Proterozoic tectonics.
# *Geology*, 54(4), 306–310. https://doi.org/10.1130/G54232.1
#
# Leprêtre, R., Missenard, Y., Barbarand, J., Gautheron, C., Jouvie, I., & Saddiqi, O. (2018). Polyphased
# inversions of an intracontinental rift: Case study of the Marrakech High Atlas, Morocco. *Tectonics*, 37(3),
# 818–841. https://doi.org/10.1002/2017TC004693
#
# Marshak, S., Karlstrom, K., & Timmons, J. M. (2000). Inversion of Proterozoic extensional faults: An
# explanation for the pattern of Laramide and Ancestral Rockies intracratonic deformation, United States.
# *Geology*, 28(8), 735–738. https://doi.org/10.1130/0091-7613(2000)28<735:IOPEFA>2.0.CO;2
#
# McKenzie, D. (1978). Some remarks on the development of sedimentary basins. *Earth and Planetary Science
# Letters*, 40(1), 25–32. https://doi.org/10.1016/0012-821X(78)90071-7
#
# Paul, E., Flöttmann, T., & Sandiford, M. (1999). Structural geometry and controls on basement-involved
# deformation in the northern Flinders Ranges, Adelaide Fold Belt, South Australia. *Australian Journal of
# Earth Sciences*, 46(3), 343–354. https://doi.org/10.1046/j.1440-0952.1999.00711.x
#
# Sandiford, M., Paul, E., & Flöttmann, T. (1998). Sedimentary thickness variations and deformation intensity
# during basin inversion in the Flinders Ranges, South Australia. *Journal of Structural Geology*, 20(12),
# 1721–1731. https://doi.org/10.1016/S0191-8141(98)00088-1
#
# Timmons, J. M., Karlstrom, K. E., Dehler, C. M., Geissman, J. W., & Heizler, M. T. (2001). Proterozoic multistage
# (ca. 1.1 and 0.8 Ga) extension recorded in the Grand Canyon Supergroup and establishment of northwest- and
# north-trending tectonic grains in the southwestern United States. *Geological Society of America
# Bulletin*, 113(2), 163–181. https://doi.org/10.1130/0016-7606(2001)113<0163:PMCAGE>2.0.CO;2
#
# Vacherat, A., Mouthereau, F., Pik, R., Bellahsen, N., Gautheron, C., Bernet, M., Daudet, M., Balansa, J.,
# Tibari, B., Pinna Jamme, R., & Radal, J. (2016). Rift-to-collision transition recorded by tectonothermal
# evolution of the northern Pyrenees. *Tectonics*, 35(4), 907–933. https://doi.org/10.1002/2015TC004016
#
# Vasey, D. A., Naliboff, J. B., Cowgill, E., Brune, S., Glerum, A., & Zwaan, F. (2024). Impact of rift history
# on the structural style of intracontinental rift-inversion orogens. *Geology*, 52(6), 429–434.
# https://doi.org/10.1130/G51489.1
