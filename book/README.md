# The book

*Modelling the Solid Earth* goes with the notebooks. For each of them it has a chapter that says what question the model
answers, what lies behind it, how to read its figures, and what to try. Every release has it as a
[PDF](https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/releases/latest/download/Modelling-the-Solid-Earth.pdf).

This folder holds what it is made of.

| | |
|---|---|
| `chapters/` | the text, in Markdown: `A1` to `A3` before the tutorials, `T00` to `T22`, and `Z0` to `Z2` behind them |
| `parts/` | a few words on each part, for the page before it |
| `drawings/` | the drawings, one function in Python for each |
| `pictures/` | a picture of JupyterLab |
| `references.bib` | what the chapters cite |
| `layout.typ`, `front.typ`, `filter.lua` | the look of the pages, the first pages, and what the chapters use beyond plain Markdown |
| `fonts/` | Source Serif, Source Sans and Source Code, under the [SIL Open Font Licence](fonts/LICENSE) |

## Building it

```bash
conda activate geodyn-pygmt
python -m pip install -r book/requirements.txt
python tools/build_book.py                # the whole book, in book/build/
python tools/build_book.py --only T01     # one chapter, while you write
python tools/build_book.py --picture images/book.png    # with a new picture for the front page
```

The figures of the notebooks, their titles and their runtimes are taken from the notebooks themselves. So a figure that
changes in a notebook changes in the book when it is built again, and nothing is copied by hand. `book.yml` builds the book for
every pull request that touches it, and adds it to each release.

## Writing a chapter

A chapter begins with a question and with a story that makes one want to know the answer. Then come the ideas, one at a time and
each with a drawing, then the notebook, and at the end four questions and a few words on what to read next.
`tests/test_book.py` checks that the parts are there, that every figure is mentioned, that every reference is in the list and every
one in the list is cited, and that each change in the table *Try it* can be made in the notebook.

* `::: key`, `::: hand`, `::: care` and `::: try` make the boxes, and `:::` ends them. `::: whole` keeps a short table on one page.
* `[grid]{.term def="The points at which a model knows its values."}` explains a word in the margin, and puts it into the list of
  words at the end.
* `figures/T01_2.png` is the second figure of notebook T01. `drawings/t01_heat.svg` is what the function `t01_heat` in
  `drawings/t01.py` returns.
* `<!-- course/basin.py, cell 2 -->` shows a piece of a program, from one `# %%` to the next. No line of it may be longer than 66 letters.
* `python tools/add_reference.py 10.1029/92jb02117` adds a reference to the list by its DOI. Read what it prints: titles come
  as the publisher has registered them, with odd capitals at times.
* Whatever the text says about a result has to come from the notebook, and whatever the table promises has to have been tried.
