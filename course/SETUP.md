# Setting up your computer

Do this at home, a few days before the course. It takes about twenty minutes, most of which is
downloading (0.8 GB), and 5 GB of free disk space. You need no administrator rights. The steps are the same on macOS,
Windows and Linux unless they say otherwise.

Commands go into a terminal: **Terminal** on macOS and Linux, **Miniforge Prompt** on Windows, which
step 1 installs. Copy a command, paste it, and press Enter.

## 1. Miniforge

Miniforge brings Python and `conda`, the program that fetches everything else. If you have Anaconda or
Miniconda already, use that and go on to step 2.

Get the installer for your computer from <https://conda-forge.org/download/>:

| Computer | File |
|---|---|
| Mac with an Apple chip | `Miniforge3-Darwin-arm64.sh` |
| Mac with an Intel chip | `Miniforge3-Darwin-x86_64.sh` |
| Windows | `Miniforge3-Windows-x86_64.exe` |
| Linux | `Miniforge3-Linux-x86_64.sh` |

**Windows:** double-click the file and accept what it suggests. Then open **Miniforge Prompt** from the
Start menu.

**macOS and Linux:** run the file in a terminal, for example with

```
bash ~/Downloads/Miniforge3-Darwin-arm64.sh
```

Read the licence with Enter, answer `yes`, accept the folder, and answer `yes` again when it offers to
initialise the shell. Then close the terminal and open a new one. Its prompt starts with `(base)` now.

## 2. The notebooks

Download <https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/archive/refs/heads/main.zip> (11 MB),
unzip it in your Documents folder, and rename the folder `Geodynamics-pyGMT-tutorials-main` to
`Geodynamics-pyGMT-tutorials`. It holds `Notebooks`, `course`, `environment.yml` and a few more.

If you use git, clone the repository there instead:

```
cd ~/Documents
git clone https://github.com/EarthByte/Geodynamics-pyGMT-tutorials.git
```

## 3. The environment

Go to that folder in the terminal. On macOS and Linux:

```
cd ~/Documents/Geodynamics-pyGMT-tutorials
```

On Windows:

```
cd %USERPROFILE%\Documents\Geodynamics-pyGMT-tutorials
```

Then make the environment, a set of packages of its own that leaves the rest of your computer alone. This is the step that
downloads.

```
conda env create -f environment.yml
conda activate geodyn-pygmt
```

The prompt starts with `(geodyn-pygmt)` now. Every new terminal needs `conda activate geodyn-pygmt` again.

## 4. The check

In the same terminal:

```
python course/setup_check.py
```

It tries everything that the course needs, within about a minute, and ends with one of two lines:

* `READY: everything that the course needs works on this computer.` That is all.
* `NOT READY.` Look for the lines with `FAIL`, and in the table below.

It also draws a picture, `course/setup_check.png`: hot rock rising on the left, cold rock sinking on the right.

## On the day

Bring the computer, charged, and its charger. Go to the folder as in step 3, then:

```
conda activate geodyn-pygmt
jupyter lab
```

JupyterLab opens in your browser. The notebooks are in the folder `Notebooks`, in the panel on the left. To stop
it, press Ctrl+C twice in the terminal.

## If something fails

| What you see | What to do |
|---|---|
| `conda: command not found`, or `'conda' is not recognized` | Close the terminal and open a new one. On Windows it has to be **Miniforge Prompt**, not the Command Prompt |
| `conda env create` stops while it downloads | Give the same command again. Networks of universities and companies sometimes block it: try at home |
| `prefix already exists` | You have made the environment before. `conda env update -f environment.yml --prune` brings it up to date |
| `can't open file 'course/setup_check.py'` | You are in another folder. Give the `cd` command of step 3 first |
| `FAIL` beside a package | Does the prompt start with `(geodyn-pygmt)`? If not, `conda activate geodyn-pygmt`, and check again |
| `FAIL` beside GMT or the picture | Start afresh: `conda env remove -n geodyn-pygmt`, then step 3 |
| A cell shows `[*]` and never finishes | In JupyterLab, **Kernel > Restart Kernel and Run All Cells** |

If it still says `NOT READY`, send the whole output of the check to whoever teaches the course, before the day.

## The container, for the other half of the suite

The course needs none of this. Notebooks T07 to T15, T17 to T19 and T21 run G-ADOPT, a finite-element code that conda does
not install. They run in a container, which the [front page](../README.md#the-container) describes. The check
works there as well.
