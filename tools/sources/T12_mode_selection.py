# %% [markdown]
# # T12 — One rift or many: what the heat in a continent decides
#
# **Part 3, the lithosphere.**
#
# Pull a continent apart and it may open in one place. The Rhine graben is a
# single valley a few tens of kilometres wide, with little happening on either
# side. Or it may give way everywhere at once: the Basin and Range of the western
# United States and the Aegean are hundreds of kilometres of valleys and ridges,
# one after another. Buck (1991) worked out what decides between the two and put
# it on a map whose axes are the thickness of the crust and its heat.
#
# T11 cannot say where its rift belongs on that map, because it was told to be
# one. A weak patch in the middle of the box says *here*, and one patch makes one
# rift. In this notebook the crust is a little stronger here and a little weaker
# there, at random, and the lithosphere has to choose for itself. The box is twice
# as wide as before, to leave it the choice.
#
# ## Learning objectives
#
# 1. Vary one property of a lithosphere at a time, and recognise a set-up in which
#    two change together.
# 2. Predict from a strength envelope whether a lithosphere gains anything by
#    gathering its deformation in one place.
# 3. Test the prediction on models that are free to choose.
# 4. Follow a lithosphere from one style to the other, and say what carries it
#    there.
# 5. Say which features of a result belong to the random start and to the box.
#
# ## Prerequisites and runtime
#
# * T10 and T11.
# * Runs in
#   [the container](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials#the-container).
# * **Runtime: about 14 minutes** on two cores, for four model runs.

# %%
# === USER CONFIGURATION ===
CRUST_KM = (30, 45)       # thin and thick crust, half of it upper, half lower crust
MOHO_C = (500, 700)       # cold and hot: the temperature at the base of the crust, °C
NX, NY = 128, 32          # cells across and down a box of 400 km by 100 km
DT = 5e-3                 # longest timestep, in units of H/U0 = 40 Myr
STEPS, LONG = 60, 130     # length of the cold runs, and of the hot ones
NOISE = 1                 # which field of random weakness to start from

# %%
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "..")
from geodynkit import launch, lithosphere as LI, plotting

DRIVER = os.path.join("..", "tools", "gadopt_orogen_case.py")
MODEL = dict(mode="extension", base="open", width_km=400, nx=NX, ny=NY,
             seed_mode="random", rng=NOISE, dt_max=DT)
(THIN, THICK), (COLD, HOT) = CRUST_KM, MOHO_C
COLUMNS = {"thin, cold": (THIN, COLD), "thick, cold": (THICK, COLD),
           "thin, hot": (THIN, HOT), "thick, hot": (THICK, HOT)}
COLOUR = {COLD: "C0", HOT: "C3"}
YEAR = 86400 * 365.25

# %% [markdown]
# ## 1. Four continents, one difference at a time
#
# T10 and T11 held the base of the box at the temperature of the mantle adiabat.
# The temperature of everything above follows from that, and so does this:

# %%
print("base of the box at 1340 °C, as in T10 and T11")
for crust in (30, 35, 40, 45):
    column = LI.scaled_column(crust)
    heat_flow = LI.heat_flow_for_base_temperature(1613.0, column)
    moho = LI.geotherm(crust, column, surface_heat_flow=heat_flow) - 273.15
    print(f"  {crust} km of crust: {moho:3.0f} °C at the Moho")

# %% [markdown]
# Rock in the crust makes heat, so in that set-up thicker crust is also hotter
# crust. From 30 to 45 km the Moho warms by more than 200 °C. Whoever compares two
# of these columns has changed two things at once, and cannot say afterwards which
# of them mattered.
#
# So this notebook sets the two separately and takes all four combinations.
# `lithosphere.plate_geotherm` builds a geotherm to order from the temperature at
# the Moho. The crust conducts with the heat it makes itself, the mantle below
# carries what is left, and where that line meets the adiabat the plate ends. A hot
# Moho does not stand for a hotter mantle. It stands for a thinner plate on the
# same mantle, as under a region that was hot or thick not long ago.

# %%
z = np.linspace(0.0, 100.0, 2001)
column, temperature = {}, {}
print(f"{'':>12} {'crust':>7} {'Moho':>8} {'surface heat flow':>19} {'plate':>8}")
for name, (crust, moho) in COLUMNS.items():
    column[name] = LI.scaled_column(crust)
    temperature[name], info = LI.plate_geotherm(z, moho + 273.15, column[name])
    print(f"{name:>12} {crust:4d} km {moho:5d} °C {1e3 * info['surface_heat_flow']:13.0f} mW/m2 "
          f"{info['lithosphere_km']:5.0f} km")

# %% [markdown]
# ## 2. What is there to gain?
#
# A lithosphere that gathers its stretching in one place has an advantage and a
# handicap. The advantage is strain weakening. Rock that breaks loses up to three
# quarters of its friction and cohesion (T10), and it does not care how fast it is
# broken. The handicap is speed. A zone 20 km wide that takes over from 400 km has
# to stretch twenty times as fast, and rock that creeps resists more when it is
# hurried: its stress grows with the strain rate to the power $1/n$, here by a
# factor of 2 to 3.
#
# So the layers that break make a rift worth while and the layers that flow make it
# expensive. The strength envelope says which is which, and the area under it is
# the force it takes to pull the plate apart, per metre along the rift. Work it out
# twice for each column: once with the stretching spread evenly, and once with all
# of it in a zone 20 km wide, about the width of T11's rift, whose rock has weakened
# as far as it can.

# %%
APART = 0.5e-2 / YEAR            # speed at which the walls move apart, m/s
DAMPER = 3e21                    # Pa s, the regularisation of T10


def envelope(crust, moho, zone_km, plastic_strain):
    """Stress (MPa) at depths z if a zone takes up all of the stretching, and what breaks."""
    col = LI.scaled_column(crust)
    T, _ = LI.plate_geotherm(z, moho + 273.15, col)
    env = LI.strength_envelope(z, strain_rate=APART / (zone_km * 1e3), column=col,
                               temperature=T, plastic_strain=plastic_strain,
                               damper=DAMPER, mode="extension")
    return env["strength_MPa"], env["brittle_MPa"] < env["ductile_MPa"]


def force(stress):
    """Force per metre along the rift, TN/m."""
    return np.trapezoid(stress, z) * 1e6 * 1e3 / 1e12


def cost_of_a_rift(crust, moho):
    """The force one weakened zone of 20 km needs, over that of even stretching."""
    return (force(envelope(crust, moho, 20.0, 1.5)[0])
            / force(envelope(crust, moho, 400.0, 0.0)[0]))


print(f"{'':>12} {'even':>11} {'of which':>9} {'one zone':>11} {'one zone':>9}")
print(f"{'':>12} {'stretching':>11} {'breaks':>9} {'of 20 km':>11} {'/ even':>9}")
for name, (crust, moho) in COLUMNS.items():
    even, breaks = envelope(crust, moho, 400.0, 0.0)
    zone, _ = envelope(crust, moho, 20.0, 1.5)
    print(f"{name:>12} {force(even):6.1f} TN/m {100 * force(even * breaks) / force(even):7.0f} % "
          f"{force(zone):6.1f} TN/m {cost_of_a_rift(crust, moho):9.2f}")

assert all(cost_of_a_rift(c, COLD) < 0.7 for c in CRUST_KM)
assert all(cost_of_a_rift(c, HOT) > 1.05 for c in CRUST_KM)

# %%
fig, ax = plt.subplots(1, 4, figsize=(6.7, 2.6), sharey=True)
for a, (name, (crust, moho)) in zip(ax, COLUMNS.items()):
    even, _ = envelope(crust, moho, 400.0, 0.0)
    zone, _ = envelope(crust, moho, 20.0, 1.5)
    a.plot(even, z, "k-", lw=1.6, label="spread evenly")
    a.plot(zone, z, "C1-", lw=1.6, label="in one weak zone")
    a.axhline(crust, color="0.6", lw=0.8)
    a.set(xlabel="stress (MPa)", xlim=(0, 1400 if moho == COLD else 560), ylim=(100, 0))
    a.grid(alpha=0.3)
ax[0].set_ylabel("depth (km)")
ax[0].legend(frameon=False, loc="lower right")
plotting.letter(ax, COLUMNS)
plotting.finish(fig)

# %% [markdown]
# The grey line is the Moho. In the cold columns most of the strength sits in rock
# that breaks, in the crust and in the uppermost mantle, and weakening takes most
# of that away. One rift gets by with two thirds of the force. In the hot columns
# the crust still breaks and still weakens, but the mantle flows, and making it flow
# twenty times as fast eats up more than the crust has saved. One rift would cost
# more than stretching everywhere.
#
# The thickness of the crust hardly shows in the last column of the table. That is
# a prediction, and it is made before a single model has run: **the two cold
# lithospheres have every reason to make one rift, the two hot ones have none, and
# the thickness of the crust is not what decides.**
#
# ## 3. Let them choose
#
# Every point of the crust now starts with a plastic strain between 0 and 1, drawn
# at random and varying over 5 km. Rock begins to weaken at 0.5, so about half of
# the crust has a small head start on the other half. No place is marked out. The
# temperature evolves with the flow, and the rest of the set-up is T11's.
#
# The driver also records the force that the walls exert on the model, so the
# estimate of section 2 can be checked before and after.

# %%
runs = launch.launch_all(DRIVER, {
    "thick, cold": dict(crust_km=THICK, moho_c=COLD, steps=STEPS),
    "thin, hot": dict(crust_km=THIN, moho_c=HOT, steps=LONG, keep=[STEPS]),
    "thick, hot": dict(crust_km=THICK, moho_c=HOT, steps=LONG, keep=[STEPS]),
    "thin, cold": dict(crust_km=THIN, moho_c=COLD, steps=STEPS),
}, **MODEL)
runs = {name: runs[name] for name in COLUMNS}
assert all(r.result["failure"] is None for r in runs.values())
now = {name: r.states.get(STEPS, r.fields) for name, r in runs.items()}    # the hot ones go on
time, width, pull = ({name: np.array([s[key] for s in r.steps]) for name, r in runs.items()}
                     for key in ("time_myr", "half_width_km", "force_tn_m"))

when = (0, STEPS // 3 - 1, 2 * STEPS // 3 - 1, STEPS - 1)
end = f"{time['thin, cold'][-1]:.0f} Myr"
print(f"{'':>12} {'width that takes up half of the stretching':>43}   {'force (TN/m)':>28}")
print(f"{'':>12} " + "".join(f"{time['thin, cold'][k]:6.1f} Myr" for k in when)
      + f"   {'estimate':>9} {'at first':>9} {end:>8}")
for name, w in width.items():
    print(f"{name:>12} " + "".join(f"{w[k]:7.0f} km" for k in when)
          + f"   {force(envelope(*COLUMNS[name], 400.0, 0.0)[0]):9.1f}"
          + f" {-pull[name][0]:9.1f} {-pull[name][STEPS - 1]:8.1f}")

for name, (crust, moho) in COLUMNS.items():
    assert (width[name][STEPS - 1] < 40.0) == (moho == COLD)
    assert abs(-pull[name][0] / force(envelope(crust, moho, 400.0, 0.0)[0]) - 1.0) < 0.07
    assert (pull[name][STEPS - 1] / pull[name][0] < 0.7) == (moho == COLD)

# %% [markdown]
# Even stretching would need 200 of the 400 km. All four begin at about half of
# that, which is the random field showing: rock with a head start stretches faster
# from the first day. Then they part. After eight million years the cold
# lithospheres have given up all places but one, and it pays: by the end the force
# that pulls them apart has fallen by a half and by two fifths. The hot ones go on
# using most of what they had, and the force stays much as it was.

# %%
def interfaces(fig, i):
    """Draw the base of the upper crust and the Moho on panel i."""
    s = panels[i][0]
    for key in ("upper_km", "moho_km"):
        fig.plot(x=s["x_km"], y=s[key], pen="0.8p,white")


panels = [(now[name], f"{letter}  {name}, {end}") for letter, name in zip("abcd", COLUMNS)]
x, depth = now["thin, cold"]["x_km"], now["thin, cold"]["depth_km"]
fig = plotting.field_stack(
    [np.log10(s["strain_rate"]) for s, _ in panels], x, depth,
    stamps=[t for _, t in panels], kind="strain_rate", series=[-16.5, -14.3, 0.05],
    each=interfaces, label="log@-10@- strain rate", unit="1/s", width_cm=16.0)
fig.show()

# %% [markdown]
# The white lines are the base of the upper crust and the Moho. Each cold plate
# hangs on two shear zones that dip towards each other and cross in the uppermost
# mantle, and outside them it is rigid. The thicker and stronger of the two breaks
# to a greater depth, so its shear zones cross deeper and the valley between them is
# wider at the top.
#
# In the hot plates a lattice of small shear zones cuts the crust. Below the Moho
# the mantle stretches smoothly, and in the thin plate it has just begun to prefer
# one place, near x = 220 km.

# %%
fig, ax = plt.subplots(2, 2, figsize=(6.7, 3.7), sharex=True, sharey="row")
for j, crust in enumerate(CRUST_KM):
    for name, (c, moho) in COLUMNS.items():
        if c == crust:
            s = now[name]
            ax[0, j].plot(s["x_km"], s["topography_km"], COLOUR[moho], lw=1.5,
                          label=f"Moho at {moho} °C")
            ax[1, j].plot(s["x_km"], s["moho_km"], COLOUR[moho], lw=1.5)
    ax[1, j].axhline(crust, color="0.6", lw=0.8)
    ax[1, j].set_xlabel("distance (km)")
    for a in ax[:, j]:
        a.set_xlim(0, 400)
        a.grid(alpha=0.3)
ax[0, 0].set_ylabel("surface (km)")
ax[1, 0].set_ylabel("depth of the Moho (km)")
ax[1, 0].set_ylim(48, 14)
ax[0, 0].legend(frameon=False, loc="lower left")
plotting.letter(ax, [f"{THIN} km of crust", f"{THICK} km of crust", "", ""])
plotting.finish(fig)

print(f"{f'after {end}':>12} {'surface (km)':>18} {'Moho (km)':>16} {'its relief':>11}")
relief = {}
for name, s in now.items():
    top, base = s["topography_km"], s["moho_km"]
    relief[name] = np.ptp(base)
    print(f"{name:>12} {top.min():+9.1f} to {top.max():+4.1f} {base.min():9.1f} to {base.max():4.1f} "
          f"{relief[name]:8.1f} km")
assert relief["thick, hot"] < 0.25 * relief["thick, cold"]
assert min(relief["thin, cold"], relief["thick, cold"]) > 9.0

# %% [markdown]
# At the surface that makes one deep valley between raised shoulders, against a
# row of small basins and ridges. At depth the difference is as plain. Under the
# cold rifts the Moho has come up by some ten kilometres. Under the thick, hot
# crust it is flat to within two kilometres from one end of the model to the other,
# although the crust above it is broken in a dozen places. The Basin and Range looks
# like that. Seismic reflection profiles across Nevada show a Moho with some 7 km of
# relief in 450 km (Klemperer et al., 1986), below a surface of range after range.
#
# Experiments with layers of sand and silicone show the same two styles. A model
# lithosphere necks in one place if its strongest layer is the mantle just below the
# Moho, and spreads if the strength is in the crust (Brun, 1999). The envelopes of
# section 2 divide the four columns along the same line.
#
# ## 4. The whole map
#
# Four corners do not make a map. `tools/t12_sweeps.py` runs twenty columns, the
# four of this notebook among them, each with two different random fields, and keeps
# what it finds in `tools/t12_sweeps.json`. The cost of a rift from section 2 can be
# worked out for all of them and set against what the models did.

# %%
with open(os.path.join("..", "tools", "t12_sweeps.json")) as fh:
    record = {(r["crust_km"], r["moho_c"], r["rng"], r["nx"]): r for r in json.load(fh)}
crusts, mohos, fields = (sorted({key[i] for key in record}) for i in range(3))
widths = np.array([[[record[c, t, f, 128]["width_km"] for f in fields] for t in mohos]
                   for c in crusts])
cost = np.array([[cost_of_a_rift(c, t) for t in mohos] for c in crusts])
for name, (crust, moho) in COLUMNS.items():                 # the same models, run again
    if (crust, moho, NOISE, NX) in record:
        there = record[crust, moho, NOISE, NX]["width_km"]
        assert abs(there / width[name][STEPS - 1] - 1.0) < 0.05

# where T10's rule, 1340 °C at the base of the box, puts each thickness
rule = [LI.geotherm(c, LI.scaled_column(c), surface_heat_flow=LI.heat_flow_for_base_temperature(
    1613.0, LI.scaled_column(c))) - 273.15 for c in crusts]

fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.9), width_ratios=[1.2, 1])
dt, dc = mohos[1] - mohos[0], crusts[1] - crusts[0]
image = ax[0].imshow(widths.mean(axis=2), origin="lower", aspect="auto", cmap="cividis",
                     vmin=0, vmax=140, extent=(mohos[0] - dt / 2, mohos[-1] + dt / 2,
                                               crusts[0] - dc / 2, crusts[-1] + dc / 2))
ax[0].plot(rule, crusts, "o--", color="C1", ms=5, lw=1.4)
for c, row in zip(crusts, widths):
    for t, pair in zip(mohos, row):
        dark = pair.mean() < 75
        ax[0].text(t, c - 1.2, "\n".join(f"{w:.0f}" for w in pair), ha="center", va="center",
                   color="white" if dark else "black",
                   bbox=dict(facecolor=image.cmap(image.norm(pair.mean())), edgecolor="none", pad=1.5))
ax[0].set(xticks=mohos, yticks=crusts, xlabel="temperature at the Moho (°C)",
          ylabel="thickness of the crust (km)", xlim=(mohos[0] - dt, mohos[-1] + dt / 2))
fig.colorbar(image, ax=ax[0], label="width (km), mean of the two fields")

for f, marker in zip(fields, "os"):
    ax[1].scatter(cost, widths[:, :, fields.index(f)], c=np.tile(mohos, (len(crusts), 1)),
                  cmap="coolwarm", vmin=450, vmax=750, marker=marker, s=40,
                  edgecolor="k", linewidth=0.5, label=f"random field {f}")
for t, group in zip(mohos, cost.T):
    ax[1].text(group.mean(), 4, f"{t}", ha="center")
ax[1].text(0.56, 4, "°C:", ha="center")
ax[1].set(xlabel="force for one rift / force for even stretching",
          ylabel="width that takes up half\nof the stretching (km)", xlim=(0.52, 1.2), ylim=(0, 142))
ax[1].grid(alpha=0.3)
ax[1].legend(frameon=False, loc="upper left")
plotting.letter(ax, ["width after 12 Myr, for two random fields", "against the cost of a rift"])
plotting.finish(fig)

cold, warm = widths[:, :2], widths[:, 3:]
print(f"Moho at {mohos[0]} and {mohos[1]} °C: {cold.min():3.0f} to {cold.max():3.0f} km")
print(f"        {mohos[2]} °C:         {widths[:, 2].min():3.0f} to {widths[:, 2].max():3.0f} km")
print(f"        {mohos[3]} and {mohos[4]} °C: {warm.min():3.0f} to {warm.max():3.0f} km")
print(f"cost of a rift at one temperature varies by at most {np.ptp(cost, axis=0).max():.2f} "
      f"between {crusts[0]} and {crusts[-1]} km of crust")
assert cold.max() < 36 < widths[:, 2].min() and warm.min() > 50
assert np.ptp(cost, axis=0).max() < 0.1

# %% [markdown]
# Panel (a) is the map, with the width for each of the two random fields in every
# box. **It changes along its rows, between 550 and 600 °C, whatever the thickness of
# the crust.** On the cold side there is one rift every time. On the hot side the
# stretching is spread out every time, and more widely the thicker the crust. In
# between, at 600 °C, the two random fields give answers that differ by up to a factor
# of two: there the small differences at the start decide. Buck (1991) drew the
# boundary by asking whether the force on a column grows or falls as the column is
# stretched. Here it comes out of models that solve for the flow.
#
# The orange points are where T10's rule puts crust of 30 to 45 km. They run
# across the map from corner to corner. Somebody who varied the thickness with that
# rule would find one rift in thin crust and many in thick crust and credit the
# thickness. Every model in the series would be right and the conclusion wrong.
#
# Panel (b) sets the forty models against a number that was worked out on the back
# of a strength envelope. The five groups are the five temperatures, and the four
# thicknesses in each differ by less than 0.1. Where a rift saves a quarter of
# the force or more, there is one rift. Where it saves less than a tenth, or costs
# extra, there is none.
#
# ## 5. A plate does not stay where it is on the map
#
# The two hot models went on to 26 Myr.

# %%
def moho_temperature(s):
    """Temperature at the Moho (°C), averaged along the model."""
    return np.mean([np.interp(d, s["depth_km"], T)
                    for d, T in zip(s["moho_km"], s["temperature"].T)]) - 273.15


fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.6))
for name, (crust, moho) in COLUMNS.items():
    style = dict(color=COLOUR[moho], lw=1.7, ls="-" if crust == THIN else "--", label=name)
    ax[0].plot(time[name], width[name], **style)
    ax[1].plot(time[name], pull[name] / pull[name][0], **style)
ax[0].axhline(200, color="0.6", lw=0.8)
ax[0].set(ylabel="width that takes up\nhalf of the stretching (km)", ylim=(0, 210))
ax[1].set(ylabel="force on the walls / force at the start", ylim=(0.4, 1.25))
for a in ax:
    a.set(xlabel="time (Myr)", xlim=(0, time["thin, hot"][-1]))
    a.grid(alpha=0.3)
ax[1].legend(frameon=False, loc="lower right")
plotting.letter(ax)
plotting.finish(fig)

print(f"{'':>10} {'time':>9} {'crust':>10} {'Moho':>9} {'force':>11} {'width':>9}   "
      "(averages along the model)")
for name in ("thin, hot", "thick, hot"):
    for k, s in ((STEPS - 1, now[name]), (LONG - 1, runs[name].fields)):
        crust = np.mean(s["moho_km"] + s["topography_km"])
        print(f"{name:>10} {time[name][k]:5.0f} Myr {crust:7.1f} km {moho_temperature(s):6.0f} °C "
              f"{-pull[name][k]:6.1f} TN/m {width[name][k]:6.0f} km")
    low, high = (np.argmin(-pull[name][:STEPS]), STEPS + np.argmax(-pull[name][STEPS:]))
    print(f"{'':>10} its force: {-pull[name][low]:.1f} TN/m at {time[name][low]:.0f} Myr, "
          f"{-pull[name][high]:.1f} at {time[name][high]:.0f} Myr, {-pull[name][-1]:.1f} at the end")
thin = -pull["thin, hot"]
assert width["thin, hot"][-1] < 0.8 * width["thin, hot"][STEPS - 1]
assert width["thick, hot"][-1] > 80.0
assert moho_temperature(runs["thin, hot"].fields) < 600 < moho_temperature(runs["thick, hot"].fields)
assert thin[STEPS:].max() > 1.1 * thin[:STEPS].min() and thin[-1] < 0.95 * thin[STEPS:].max()

# %% [markdown]
# The grey line is even stretching. The thin, hot plate does not stay as it was. Its
# crust is down to 21 km, its Moho has come closer to the surface with it, and has
# cooled by more than a hundred degrees, because stretching as slow as this brings
# heat up less quickly than conduction carries it away. The plate has walked across
# the map, from the hot side past the boundary, and it grows stronger on the way: the
# force on its walls rises by a fifth. Now a rift pays. In the last five million years
# the stretching gathers in one place, and the force comes down again, as it did in
# the cold plates from the start. The thick crust has been stretched just as much. Its
# Moho is still deep, still nearly as hot as it was, and has no use for a rift yet.
#
# So the thickness of the crust does matter, in second place. It decides how long
# the heat lasts. Buck (1991) expected the same order of events, a wide rift first
# and a narrow one after it, and found that the southern Basin and Range agrees.
#
# ## 6. What the start and the box decide
#
# **The start chooses the place.** Every cold column of the map makes one rift, and
# makes it anywhere between x = 145 km and x = 260 km:

# %%
print("where the two sides part (km), in crust of " + ", ".join(map(str, crusts)) + " km")
for t in mohos[:2]:
    for f in fields:
        print(f"  Moho at {t} °C, random field {f}: "
              + " ".join(f"{record[c, t, f, 128]['centre_km']:5.0f}" for c in crusts))
print("\non 128 and on 192 cells across, with the same random field")
for name, (c, t) in COLUMNS.items():
    coarse, fine = (record[c, t, fields[0], n] for n in (128, 192))
    where = "" if t == HOT else f", at x = {coarse['centre_km']:.0f} and {fine['centre_km']:.0f} km"
    print(f"  {name:>11}: {coarse['width_km']:3.0f} and {fine['width_km']:3.0f} km wide{where}")
    assert abs(fine["width_km"] / coarse["width_km"] - 1.0) < 0.4
    assert t == HOT or abs(fine["centre_km"] - coarse["centre_km"]) < 10.0

# %% [markdown]
# The style is a property of the lithosphere, the position an accident of the start.
# Quote the first and not the second. The mesh decides neither: with half as many cells
# again in each direction the style is the same in all four columns, and the same random
# field puts the cold rifts in the same place.
#
# **The box sets the scale.** Its walls are mirrors, so a rift that forms at a wall
# is half a rift, and the widest answer it can give is 200 km. Read the widths on
# the hot side as "everywhere". The Basin and Range is wider than this box.
#
# **The walls pull as hard as it takes.** For the cold plates that is 21 and
# 57 TN/m at the start, several times what the motion of plates can supply. Models
# like these describe how such a plate would rift, if it did. Buck (2006) argues
# that ordinary continental lithosphere is too strong to rift at all unless magma
# opens it from below as dykes, and there is no magma here.
#
# ## Extend this
#
# * Put T10's patch in place of the random field (`seed_mode="centre"`,
#   `seed_km=10`) in the thick, hot column. Does a lithosphere that would rather
#   stretch everywhere make one rift when it is told where?
# * Pull four times as fast (`rate_cm_yr=1.0`). Work out the cost of a rift first,
#   with `APART` to match: it goes up. Then ask how much of that belongs to the rock
#   and how much to the damper, which is a viscosity too (`DAMPER = 0`), and what
#   damper the faster model ought to have.
# * Run the thick, hot column on to 200 steps. How far across the map does it get in
#   40 Myr, and has it chosen by then?
# * Add a column on T10's rule to the map, 32 km of crust at 490 °C, say. Predict its
#   width from both panels before you run it.
#
# **Next:** T13 turns the walls round and pushes. The same rock is then three times
# as strong.
#
# ## References
#
# Brun, J.-P. (1999). Narrow rifts versus wide rifts: Inferences for the mechanics
# of rifting from laboratory experiments. *Philosophical Transactions of the Royal
# Society A*, 357(1753), 695–712. https://doi.org/10.1098/rsta.1999.0349
#
# Buck, W. R. (1991). Modes of continental lithospheric extension. *Journal of
# Geophysical Research*, 96(B12), 20161–20178. https://doi.org/10.1029/91JB01485
#
# Buck, W. R. (2006). The role of magma in the development of the Afro-Arabian Rift
# System. *Geological Society, London, Special Publications*, 259, 43–54.
# https://doi.org/10.1144/GSL.SP.2006.259.01.05
#
# Klemperer, S. L., Hauge, T. A., Hauser, E. C., Oliver, J. E., & Potter, C. J.
# (1986). The Moho in the northern Basin and Range province, Nevada, along the COCORP
# 40°N seismic-reflection transect. *Geological Society of America Bulletin*, 97(5),
# 603–618. https://doi.org/10.1130/0016-7606(1986)97%3C603:TMITNB%3E2.0.CO;2
