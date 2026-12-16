# Phase 00: Workspace, Git and reproducible environments

**Goal:** anyone can clone Cognivex, run one command and get exactly the same Python, the same
packages and the same quality checks, both on a laptop and in CI.

## 1. Git: the parts interviewers ask about

| Task | Command | Remember |
|---|---|---|
| Daily loop | `git status` → `git add <file>` → `git commit -m "type: msg"` → `git push` | Stage only intended files; check with `git diff --staged` |
| Update main | `git switch main && git pull --ff-only origin main` | `--ff-only` refuses to create a surprise merge |
| New branch | `git switch -c feat/thing` | Never develop on `main` |
| Merge | `git merge feat/thing` | Fast-forward if `main` has no new commits; otherwise a merge commit with two parents |
| Delete branch | `git branch -d` (safe) / `-D` (force) | `-d` refuses unmerged work; `git reflog` can recover |
| Stash | `git stash -u`, `git stash list`, `git stash pop` | `-u` includes untracked files |
| History | `git log --oneline --graph --all`, `git log -S "text"` | `-S` finds when text was added/removed |
| Diff | `git diff` (unstaged), `git diff --staged` (what will be committed) | Review before every commit |

### Merge conflicts

A conflict happens when two branches change **the same lines** of a file differently, when one
deletes a file the other edits, or when both add the same new file.

```text
<<<<<<< HEAD
your side (the branch you are on)
=======
their side (the branch being merged in)
>>>>>>> feat/greeting
```

Resolve it like this: run `git status` to find the "both modified" files, then edit each one to its
final content and delete the markers. **Test** the result, `git add` each file to mark it resolved,
and finish with `git commit`. To cancel instead, run `git merge --abort`.

### Pull requests and review

A PR asks for a branch to be merged into `main`. It shows the diff, runs CI and collects review.
In Cognivex, CI (`.github/workflows/ci.yml`) runs lint, type checks and tests on every PR. Good PRs
are small, explain *why* the change is needed, and report real test results.

## 2. Virtual environments and lock files

* A **virtual environment** (`.venv/`) gives one project its own isolated packages, so project A's
  `pandas 1.5` can't break project B's `pandas 2.x`.
* `.venv/` is **never committed**: it's large, machine-specific (paths, compiled for your OS/CPU),
  and can be rebuilt in seconds.
* Reproducibility comes from **pinning exact versions of the whole dependency tree**, which
  includes **transitive dependencies**. When you ask for 3 tools (`ruff`, `mypy`, `pytest`), you
  get 12 packages.

| File | What it is | Commit? |
|---|---|---|
| `pyproject.toml` | The recipe: what we need, as version **ranges** (`pytest>=9.2`) | Yes |
| `uv.lock` | The receipt: the **exact** version of every package, for every platform | Yes |
| `.python-version` | The exact interpreter (`3.12`) that uv uses for this repo | Yes |
| `.venv/` | The built output | No (git-ignored) |

Rule of thumb: **commit the recipe, ignore anything you can rebuild from it.**

`requires-python = ">=3.12"` says which versions are **permitted**. `.python-version` says which
one is **used**. Permitted isn't the same as tested.

## 3. PATH and environment variables

An environment variable is a named value that the shell passes to every program it starts
(`echo $HOME`). `PATH` is the list of folders, separated by `:`, that the shell searches **left to
right** for a command. The **first match wins**, and `which python` shows which one that is.

`source .venv/bin/activate` **prepends** `.venv/bin` to `PATH`, so `python` resolves to the
project's interpreter. `deactivate` restores the old `PATH`. `uv run <cmd>` finds the nearest
`pyproject.toml` and runs the command inside that project's `.venv` **without changing your
shell**, which makes it safer for scripts and CI.

Don't use the system Python (`/usr/bin/python3`). It belongs to macOS, changes with OS updates,
needs admin rights to modify, and installing into it can break system tools.

## 4. Code tour

| File | Purpose |
|---|---|
| `pyproject.toml` | Workspace root: members, dependency groups, ruff/mypy/pytest config |
| `packages/cognivex_ml/` | The framework-free ML package (src layout) |
| `uv.lock` | Exact versions, committed |
| `Makefile` | `make install`, `make check`, `make docs-serve` |
| `.github/workflows/ci.yml` | Runs `uv sync --locked`, ruff, mypy and pytest on every PR |
| `.github/workflows/docs.yml` | Builds this site with MkDocs and deploys it to GitHub Pages |

**Tooling:**

* **ruff** lints (finds bugs, security smells and unused imports) and formats code.
* **mypy `--strict`** checks type hints statically.
* **pytest** runs the tests.

`uv sync --locked` fails if `uv.lock` is out of date with `pyproject.toml`. That stops CI from
silently testing a different environment.

## 5. Run it

```bash
make install
uv run which python          # predict: which folder?
make check
git status                   # predict: is .venv listed? why not?
```

## 6. Interview questions

1. Why commit `uv.lock` but not `.venv/`?
2. You pinned `fastapi==0.115.0`. Why can a teammate still get a different environment without a
   lock file?
3. What exactly does `source .venv/bin/activate` change, and why does that change which `python`
   runs?
4. What is the difference between `requires-python` and `.python-version`?
5. When does Git fast-forward, and when does it create a merge commit?
6. Walk through resolving a merge conflict. How do you abort one?
7. What does `git diff --staged` show that `git diff` does not?
