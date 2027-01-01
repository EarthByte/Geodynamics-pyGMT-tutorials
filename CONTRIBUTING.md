# Contributing

Questions, faults and ideas are all welcome as an
[issue](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/issues).

**Something does not work.** Say which notebook and which cell, paste the end of the error, and say how you run
it (the conda environment, the container or a BinderHub) and on which system. If you have changed a number at the top
of the notebook, try it as it came first: its checks belong to the original numbers.

**A result looks wrong.** Say what you expected and where that comes from, be it a paper, a formula or another code.
The notebooks check themselves, but only against what somebody has thought of.

**You teach with the suite.** Tell us which notebooks you use and for whom, and where students get stuck. That is what
the next version is made from.

**You want to change a notebook.** Edit its source, the plain Python file in
[`tools/sources/`](tools/sources/), and not the `.ipynb` file. [`Notebooks/README.md`](Notebooks/README.md) has the four
commands that turn a source into an executed notebook, and says what all notebooks have in common. Then open a pull
request. GitHub runs the tests and the notebooks for it.

**You want to add one.** Open an issue first, so that nobody builds the same thing twice. A notebook of this suite asks one
question and answers it with a model that runs on two cores in a quarter of an hour at most. It tests that model against
something from outside, and it ends with exercises that have been tried and with references that have links.

**You want to change the book.** Its chapters are plain Markdown in [`book/chapters/`](book/chapters/), and
[`book/README.md`](book/README.md) says how to build it. If a notebook changes, its chapter may have to change with it.

Your name goes into [`CONTRIBUTORS.md`](CONTRIBUTORS.md), with what you have added. Put it there in the same pull request.

Code that you contribute comes under the BSD 3-Clause licence and text under CC BY 4.0, like the rest. For that reason
code from projects under the GPL or LGPL cannot be taken in. Published formulae and values can, with their reference.
