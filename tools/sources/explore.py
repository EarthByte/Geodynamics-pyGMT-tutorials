# %% [markdown]
# # Three figures to play with
#
# Mountain belts and rifts turn on a few numbers: how hot a plate is, how stiff it is and how slippery its
# faults are. Here you can move them. Each figure below has sliders. Move one, let go, and the
# functions of the suite work the figure out anew.
#
# The sliders need a running notebook. Open this one in JupyterLab, in either environment, and choose
# **Run > Run All Cells**. On GitHub there is only the text, and a picture of the first one:
#
# ![Five sliders, and under them the temperature and the strength of a plate](../images/explore.png)
#
# Say what you expect before you let go of a slider. [ANSWERS.md](ANSWERS.md#three-figures-to-play-with) has what
# we found.

# %%
import sys

sys.path.insert(0, "..")
from geodynkit import explore

# %% [markdown]
# ## 1. How strong is a plate?
#
# (a) is the temperature in the plate, (b) the stress that it takes to deform the rock at each depth. Where
# the area is orange the rock breaks, where it is blue it flows. The dashed line is the Moho, and the grey one
# the base of the upper crust. The whole area is the force on the plate, for every metre of its
# edge. [T10](../Notebooks/T10_rifting.ipynb) explains the figure, and [T13](../Notebooks/T13_shortening.ipynb) and
# [T18](../Notebooks/T18_cold_and_hot_orogens.ipynb) build mountains with it.

# %%
explore.strength()

# %% [markdown]
# 1. Make the plate hotter until the force that holds up Tibet can shorten it. How hot is its Moho then, and which
#    part of the plate has stopped mattering on the way?
# 2. Go back to 550 °C and pull instead of pushing. Rock that breaks is three times weaker when it is
#    pulled. Why is the plate not?
# 3. Thicken the crust, and leave the temperature at its base where it is. Does the plate get weaker or stronger? Try
#    the same at 750 °C.
# 4. Weaken the faults of a cold plate and of a hot one. Which of the two can be pushed now?

# %% [markdown]
# ## 2. How does a plate bend?
#
# A mountain range is laid on a plate that floats on the mantle. (a) is the surface, and for comparison the range as
# it would float if there were no plate. (b) is a cut through both, stretched upwards.
# [T17](../Notebooks/T17_isostasy.ipynb) takes a mountain belt apart in this way.

# %%
explore.bending()

# %% [markdown]
# 1. Make the range wider. When does it float as if there were no plate?
# 2. Make the plate thinner and thicker. How far from the range does the plain stand highest, and how could you
#    use that on a real plate?
# 3. Push. What happens to the range when the push comes close to what folds the plate?

# %% [markdown]
# ## 3. How steep is a mountain front?
#
# (a) is a wedge of rock that is pushed over a fault and is about to break everywhere at once, and (b) the slope of its
# surface for every dip of the fault. The diamonds are two real wedges, one off Japan (Nankai) and one off
# New Zealand (Hikurangi). [T20](../Notebooks/T20_critical_taper.ipynb) has the theory, and builds such wedges out of sand.

# %%
explore.wedge()

# %% [markdown]
# 1. Bring the line through the diamond of Nankai, and then through that of Hikurangi. How slippery are their faults?
# 2. Nobody knows the friction of the rock there. Change it, and bring the line back. What stays the same?
# 3. Give the fault 10°. At what dip does it need no slope at the surface at all?
