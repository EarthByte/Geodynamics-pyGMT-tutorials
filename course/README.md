# Geodynamic models on a laptop

A course of two hours, hands-on, that anybody can take to a class, a workshop or a conference. Everyone runs three or four
notebooks of this suite on their own computer and changes a number in each. They see a model go to pieces, a benchmark
reproduced, and a mountain front or a mantle come out of a handful of equations.

No experience with models is needed, and hardly any with Python. The course uses notebooks that need no
container, so it runs wherever conda does.

By the end you will be able to

* run a model, change it, and say beforehand what should happen;
* tell a model that is stable from one that is right, and find out how far off it is;
* say what the Rayleigh number does to convection, or a friction angle to a mountain front;
* ask the questions that decide whether to believe a model, your own or somebody else's.

## Before the course

Set up your computer at home, a few days before. It takes about twenty minutes, and the download is most of that.

1. Follow [SETUP.md](SETUP.md).
2. Run `python course/setup_check.py`. It ends with `READY` when all is well.
3. Look through [WORDS.md](WORDS.md). It explains the words that geologists and modellers use, and the units.
4. If you have an evening, read the first pages of [the book](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/releases/latest/download/Modelling-the-Solid-Earth.pdf)
   and its chapters T01 and T06. They explain what the first two notebooks are about.

A room full of people cannot download 0.8 GB each over one network, so please do this in time. If the check says `NOT READY`,
send its output to whoever teaches the course.

## Programme

| Time | | What happens |
|---|---|---|
| 0:00 | Welcome | JupyterLab opens for everybody. How a notebook works, and what all of them have in common |
| 0:10 | Tutorial 1: heat | [T01](../Notebooks/T01_heat_conduction_and_stability.ipynb): a model that explodes, one that seems fine and is not, and one that is right |
| 0:30 | Tutorial 2: convection | [T06](../Notebooks/T06_thermal_convection_blankenbach.ipynb): a published benchmark, three wrong answers, and the right one out of two of them |
| 0:55 | Break | Choose a track and start its first notebook. It works while you have a coffee |
| 1:05 | One of three tracks | |
| | *Mountains* | [T20](../Notebooks/T20_critical_taper.ipynb), sand in front of a bulldozer; [T16](../Notebooks/T16_thickened_crust_thermal_clock.ipynb), when a mountain belt melts |
| | *Mantle* | [T22](../Notebooks/T22_three_dimensions.ipynb), convection in three dimensions |
| | *Numerics* | [T03](../Notebooks/T03_advection_schemes.ipynb), moving a shape; [T04](../Notebooks/T04_stokes_flow_and_verification.ipynb), knowing that a solver is right |
| 1:40 | What the tracks found | One figure and one sentence from each |
| 1:50 | Where to go from here | What a research code adds ([T07](../Notebooks/T07_gadopt_base_case.ipynb) and [T15](../Notebooks/T15_plate_driven_annulus.ipynb), read on GitHub), and three questions to ask of any model |

[TUTORIALS.md](TUTORIALS.md) has the steps for each notebook: what to look at, which number to change, and what to think about.

The three questions to end with are those that the notebooks ask of themselves. Does the answer stay the same on a finer
grid? What has the model been tested against? And what would have to be different for it to come out otherwise?

## If you teach it

* Send people to [SETUP.md](SETUP.md) a week ahead, and ask them for the last line of the setup check.
* Let everybody guess before they run a change. Predictions that fail are the best part of the course.
* The notebooks are stored with their figures. You can show any of them from GitHub, on a computer that has nothing installed.
* When a number has been changed, a notebook may print `does not hold with your changes`. That is one of its checks, which
  belonged to the old number. It is worth a minute of discussion.
* [ANSWERS.md](ANSWERS.md) has what comes out of the exercises at the end of all notebooks, and of the changes in these notes.
* [explore.ipynb](explore.ipynb) has three figures with sliders: the strength of a plate, a plate that bends, and the slope of
  a mountain front. They are good for a lecture, and for those who are done early.
* T20 and T22 take three to four minutes, and longer when a laptop runs on its battery. That is why they start before the break.

## A semester

With a practical of two hours each week the whole suite makes a course. Run the notebook together, then let everybody do the
exercise and hand in a figure with three sentences: what they expected, what came out, and why.

| Week | Notebooks | The question | To hand in |
|---|---|---|---|
| 1 | T00, T01 | Is a stable model a right one? | T01, exercise 4: a scheme of second order |
| 2 | T02 | How long does an intrusion stay hot? | T02, exercise 2: a second sill |
| 3 | T03 | What becomes of a sharp boundary that moves? | T03, exercise 2: a scheme with a limiter |
| 4 | T04 | How do you know that a solver is right? | T04, exercise 5: a jump in viscosity |
| 5 | T05 | What is the viscosity of a cell that holds two rocks? | T05, exercise 3: a block that is not so stiff |
| 6 | T06 | What does one number say about a convecting mantle? | T06, exercise 3: rock that softens when it is hot |
| 7 | T07, T08 | What does a research code do differently? | T07, exercise 3: which of two codes is closer? |
| 8 | T09, T10, [explore.ipynb](explore.ipynb) | Where does rock break, and why there? | T10, exercise 1: thinner and thicker crust |
| 9 | T11, T12 | When does a continent make one rift, and when many? | T12, exercise 2: a faster pull |
| 10 | T13, T17 | Why are mountains harder to make, and what holds them up? | T17, exercise 1: sediment in the troughs |
| 11 | T16, T18, T19 | What does heat do to a mountain belt? | T16, exercise 2: a lower crust that does not melt |
| 12 | T14, T15 or T20, T21, T22 | A question of your own | a notebook with one change and a figure |

For week 12, the last chapter of [the book](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/releases/latest/download/Modelling-the-Solid-Earth.pdf),
*A model of your own*, goes from a question to a measurement with a small example, [basin.py](basin.py).

From week 7 on most notebooks need [the container](../README.md#the-container). T16, T20 and T22 do not. A course without it can take T16, T20
and T22 after week 6, and read the others on GitHub.
