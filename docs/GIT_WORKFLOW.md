# Git Workflow

## 1. Repository facts (verified at setup)

- Remote: `origin` → `github.com/omkarbandikatte/Cognivex` (public), default branch `main`.
- Branch protection on `main`: **none** (recommendation below). Merge commits allowed.
- `CLAUDE.md` is git-ignored by the owner's choice; it lives locally only.

## 2. Branching

- Never develop on `main`. One branch per independent module, feature, fix, docs or infra task,
  created from an up-to-date `main`.
- Names: `feat/phase-XX-module-name`, `fix/…`, `docs/…`, `refactor/…`, `test/…`, `chore/…`,
  `infra/…`, `security/…`, `experiment/…`.
- An unfinished learning module stays on its existing branch across sessions.

## 3. Start of work

```bash
git status                       # must be clean, or changes preserved
git fetch origin
git switch main
git pull --ff-only origin main   # stop on divergence; never reset it away
git switch -c feat/phase-01-python-foundations
```

## 4. Commits

[Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `test:`,
`refactor:`, `perf:`, `chore:`, `ci:`, `build:`. Commits are small and logical. Stage
intentionally (`git add <paths>`, review with `git diff --staged`).

## 5. Before merge

Run lint, format, types, tests, security checks and benchmarks as applicable. Update docs and
learning state. Verify the acceptance criteria and the learning gate. Report the actual results.

## 6. Pull request and merge

```bash
git push -u origin <branch>
gh pr create --base main --title "<type>: <summary>" --body-file <file>
gh pr checks --watch             # once CI exists
gh pr merge --merge --delete-branch
git switch main && git pull --ff-only origin main
git branch -d <branch>           # if still present locally
```

PR bodies contain the implementation details, design decisions, actual test results and a
**non-sensitive** learning status (for example "assessment passed"; never answers or scores).

## 7. Safety rules

No force-push, no rewriting shared history, no destructive reset/clean, no deleting unmerged
work, no bypassing checks or using admin overrides. Visibility, remotes and branch protection
change only with approval.

## 8. Recommended (needs your approval)

Enable branch protection on `main` once CI exists (Phase 01.14): require PRs, require the status
checks to pass, and disallow force-pushes. Optionally enable "automatically delete head
branches".
