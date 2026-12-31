# Tutorial notes

These go with the [course](README.md). For each notebook they say what it is about, what to look at, which number to
change, and what to think about. You do not have to write code. If you fall behind, go to where the group is, since every
notebook runs by itself. Words that are new to you are in [WORDS.md](WORDS.md).

## Running a notebook

Start JupyterLab as in [SETUP.md](SETUP.md#on-the-day), open the folder `Notebooks` on the left, and double-click a notebook.

* A notebook is a column of cells. Some hold text, the others code. **Shift+Enter** runs a cell and goes to the
  next. **Run > Run All Cells** runs them all. A cell shows `[*]` while it is at work and a number when it is done.
* The first code cell is headed `USER CONFIGURATION`. It holds the numbers that are worth changing. Change one, then
  **Run > Run All Cells** again.
* The notebooks check what they say. When you have changed a number, some of these checks no longer hold. A line then
  tells you so, `does not hold with your changes`, and the notebook goes on. Nothing is broken. Why it fails is a good
  question.
* **Kernel > Interrupt Kernel** stops a cell that takes too long, and **Kernel > Restart Kernel and Run All Cells**
  starts afresh.
* To keep the original, save your version under another name in the same folder: **File > Save Notebook As…**

---

## For a spare moment: figures with sliders

[`explore.ipynb`](explore.ipynb) in this folder has three figures that answer at once: how strong a plate is, how it
bends under a mountain range, and how steep a mountain front is. Run all cells and move the sliders. The questions below
each figure go well with the *Mountains* track, or with ten minutes at the end.

![Five sliders, and under them the temperature and the strength of a plate](../images/explore.png)

---

## Tutorial 1: heat, and why stable is not the same as right (20 minutes)

**Notebook:** `T01_heat_conduction_and_stability.ipynb`, a few seconds.

**What it is about.** A warm patch in a rod cools by conduction. The answer is known exactly, so you can see what
a numerical solution gets wrong, and when it goes to pieces.

**Do this**

1. **Run > Run All Cells**.
2. In section 1, compare the two panels. Both start from the same warm patch. On the right the timestep is ten per cent longer
   than theory allows.
3. In section 2, look at the table of errors. In each row the points are twice as close as in the row before, and the error is
   four times smaller.

**Change this.** In the first cell, make the timestep of the right-hand panel only two per cent too long:

```python
OVERSHOOT = 1.02
```

The panel looks fine now. Is the scheme stable? Look for `n_bad = 250` in section 1, the number of steps, and try 1200.

Then go back to `OVERSHOOT = 1.1` and halve the timestep of the good runs:

```python
SAFETY = 0.2
```

What happens to the errors in section 2? Is it what you expected?

**Think about.** A model has run for a long time and nothing went wrong. What does that prove? And a shorter
timestep made the error larger: would you have noticed without the exact answer?

---

## Tutorial 2: convection, and a benchmark (25 minutes)

**Notebook:** `T06_thermal_convection_blankenbach.ipynb`, about a minute.

**What it is about.** Heat a box of rock from below and cool it from above. Hot rock rises, cold rock sinks, and
one number, the Rayleigh number, says how vigorously. The case in this notebook has been solved by many codes, and
Blankenbach et al. (1989) published what they agreed on.

**Do this**

1. **Run > Run All Cells**. It solves the same problem on 16, 32 and 64 cells a side. Read section 1 meanwhile.
2. In section 3, find the two thin layers, at the top and at the base, in which almost all of the temperature difference
   lies.
3. In section 5, compare the three grids with the published numbers. None of them is right. Then look at what the
   last two give together.

**Change this.** Ten times the Rayleigh number is another case of the same benchmark:

```python
RA = 1e5
```

This takes a minute or two. How many cells lie across the thin layers now (section 6)? How far off is each grid? And
the last two together?

**Think about.** Three wrong answers made a right one. What did they have to have in common? For the Earth's mantle the
Rayleigh number is a hundred times larger still, or more, and the layers get thinner with its cube root. How many cells
would you need?

---

## Mountains (35 minutes)

Start the first notebook before the break. It takes three minutes.

### Sand in front of a bulldozer

**Notebook:** `T20_critical_taper.ipynb`.

**What it is about.** A sheet is pulled under a wall, with sand on it. The sand piles up in a wedge, and the wedge always
gets the same slope. Accretionary wedges and the fronts of mountain belts are built like that.

**Do this**

1. In section 4, follow the layers through the four stages. Where the sand is dark it is breaking at that moment. Where do
   new faults start?
2. In section 5, see which slope belongs to which base. What do the dashed lines say?
3. In section 6 it rains. The wedge stops growing, although sand keeps coming.

**Change this.** Three times as much rain:

```python
RAINY, RAIN = 15, 0.3
```

Guess first: how much shorter does the belt get, and does its slope change?

**Think about.** What would happen to a mountain belt whose climate gets wetter? Which of its faults would you expect to stop?

### When a mountain belt gets hot enough to melt

**Notebook:** `T16_thickened_crust_thermal_clock.ipynb`, about a minute.

**What it is about.** Crust that has been made twice as thick is cold at first and then warms up by its own
radioactivity. After some tens of millions of years it melts.

**Do this**

1. In section 1, follow the temperature through the first 80 million years.
2. In section 4, find out which crust melts at all, and when.

**Change this.** Make the crust only one and a half times as thick:

```python
FACTOR = 1.5
```

When does it melt now, and at what depth?

**Think about.** The crust under Tibet is about twice as thick as usual. How long ago must it have become so, if it is partly
molten today?

---

## Mantle (35 minutes)

Start the notebook before the break. It takes about four minutes.

**Notebook:** `T22_three_dimensions.ipynb`.

**What it is about.** Convection in a box with three dimensions. In a slice you cannot tell a column from a sheet. Here you
can.

**Do this**

1. In section 3, look into the open box. Where does the cold rock sink, and where does the hot rock rise?
2. Then compare the three depths. What becomes of the cold net on its way down?
3. In section 4, compare the two boxes that are heated from within. In the right-hand one the lower mantle is thirty times
   as stiff as the upper mantle.

**Change this.** Take the stiff lower mantle away:

```python
STIFF, BELOW = 1.0, 0.23
```

Guess first: what becomes of the long sheets, and of the distance between them?

**Think about.** Plates are thousands of kilometres wide. Which of the two boxes is more like the Earth? What is missing in
both?

If there is time, look at `T15_plate_driven_annulus.ipynb` on GitHub, where 250 million years of plate motions drive a slice
through the mantle.

---

## Numerics (35 minutes)

### Moving a shape without smearing it

**Notebook:** `T03_advection_schemes.ipynb`, a few seconds.

**What it is about.** Four schemes carry a square and a smooth bump once round a ring. They should come back as they left.

**Do this**

1. In section 2, say what each scheme has done to the square. Has it smeared it, added ripples, or destroyed it?
2. In section 4 the timestep is five times as long. Which scheme survives, and does it get better or worse?

**Change this.** Twice as many points, and then a Courant number that is a whole number:

```python
NX = 400
```

```python
CFL_LARGE = 2.0
```

What does the first do to the diffusivity in section 5? Why is the semi-Lagrangian scheme perfect after the second?

### How to know that a flow solver is right

**Notebook:** `T04_stokes_flow_and_verification.ipynb`, about ten seconds.

**What it is about.** Slow viscous flow, the equation behind everything in this suite. There is no exact answer for a real
problem, so the notebook makes one up: it chooses a flow, works out which forces would drive it, and sees whether the
solver finds the flow again.

**Do this**

1. In section 2, look at the errors. How fast do they fall when the cells get smaller?
2. In section 3, the same solver is asked for a flow that ought to be zero, with its matrix scaled in three ways. One of them
   returns a flow, and no warning. Which number gives it away?

**Change this.** Let the viscosity rise a million times across the box, instead of a thousand:

```python
CONTRAST = 1e6
```

Does the solver still converge, and as fast?

**Think about.** Somebody shows you a model. Which three questions would you ask before you believe it?
