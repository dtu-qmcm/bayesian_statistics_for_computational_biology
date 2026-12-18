# How to do the code exercises

In the code exercises you fill in unfinished Python functions, and automatic tests tell you whether your code works. This page explains how to set up your computer and how the exercises work.

## Set up your computer

You need four things:

- **A terminal** for running commands. macOS and Linux come with one; on Windows, use PowerShell.
- **A code editor**, such as [VS Code](https://code.visualstudio.com/).
- **[git](https://git-scm.com/downloads)**, for downloading the course material and getting updates.
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**, which installs Python and the Python packages that the course uses.

Then download the course material and install its dependencies:

```sh
git clone https://github.com/dtu-qmcm/bayesian_statistics_for_computational_biology.git
cd bayesian_statistics_for_computational_biology
uv sync
```

To check that everything works, run the tests:

```sh
uv run pytest
```

pytest should report some skipped tests and no errors.

## How the exercises work

Each exercise has a module in `src/course_exercises` with some unfinished functions, and a test file in `tests`. An unfinished function has a docstring that says what it should do, and a body that raises `NotImplementedError`.

While a function is unfinished, pytest skips its tests and says which function each skipped test is waiting for. When you replace the `raise NotImplementedError` line with your own code, pytest runs that function's tests and reports whether they pass or fail.

A typical way to work:

1. Read the exercise page and the module's docstring.
2. Fill in one function.
3. Run `uv run pytest` and read the output.
4. If a test fails, read its code in the `tests` folder to see what it checks, fix your function and run the tests again.

## Solutions

The branch `solutions` contains worked solutions to every exercise. You can read them [on GitHub](https://github.com/dtu-qmcm/bayesian_statistics_for_computational_biology/tree/solutions/src/course_exercises), but try the exercise yourself first.
