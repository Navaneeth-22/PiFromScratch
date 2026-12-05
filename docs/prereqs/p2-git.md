# P2: Git essentials

**Time:** about 30 minutes · **Practice:** [`prereqs/exercises/p2_git.sh`](../../prereqs/exercises/p2_git.sh) · **Check:** `uv run pytest prereqs/tests/test_p2_git.py`

You'll clone this repository, commit your exercise solutions, and work on branches. In Part 7 (lessons 28–35) you'll
contribute to real open-source projects through pull requests. Lesson 30 goes deep on git for contributors. This
module is the everyday core you need first.

**Skip test:** if you can write the eight functions in the practice file in 15 minutes, move on to P3.

## 1. The model: snapshots

A git repository is a history of **commits**. Each commit is a snapshot of the whole project plus a message, an
author and a pointer to its parent commit. A **branch** is a movable name pointing at a commit, and `HEAD` is the
branch (or commit) you have checked out.

Your files move through three places:

```text
working tree  --git add-->  staging area (index)  --git commit-->  history
(your files)                (what the next commit will contain)
```

## 2. Starting

```bash
git clone https://github.com/OWNER/REPO.git   # copy a repository, with its full history
cd REPO
git status                                    # what changed, what's staged, which branch you're on
git config --global user.name "Your Name"     # once per machine
git config --global user.email "you@example.com"
```

## 3. The daily loop

```bash
git status                  # always look first
git diff                    # unstaged changes, line by line
git add path/to/file.py     # stage a file (git add -p lets you pick parts of files)
git diff --staged           # what will be committed
git commit -m "Add retry to the LLM client"
git log --oneline -10       # recent history, one line each
```

Write commit messages as a short imperative summary ("Add", "Fix", "Remove"), under about 70 characters, with more
detail after a blank line if needed. Commit small, related changes together.

## 4. Branches

```bash
git switch -c feature/retry   # create a branch and switch to it
git switch main               # go back to main
git branch                    # list branches
git merge feature/retry       # bring a branch's commits into the current branch
git log --oneline main..HEAD  # commits on this branch that aren't on main
git rev-list --count main..HEAD   # ...just the count
git diff --name-only main HEAD    # files that differ between main and here
```

Work on a branch for every change, so `main` stays clean and you can open a pull request from the branch.

## 5. Undoing things

| Situation | Command |
|---|---|
| Throw away uncommitted changes to a file | `git restore file.py` |
| Unstage a file but keep the changes | `git restore --staged file.py` |
| Fix the last commit's message or add a forgotten file (before pushing) | `git commit --amend` |
| Undo a pushed commit safely | `git revert <commit>` (adds a new commit that reverses it) |
| See an old version of a file | `git show HEAD~2:path/file.py` |

`git restore` and `git reset --hard` destroy uncommitted work. Run `git status` and `git diff` first.

## 6. Ignoring files

A `.gitignore` file lists patterns git should never track:

```text
.env
__pycache__/
.venv/
*.log
```

Ignore secrets (`.env`), generated files and local environments. If you committed a secret by mistake, deleting it
in a new commit isn't enough, since it's still in history. Treat the key as leaked and revoke it with the provider.

## 7. Remotes

```bash
git remote -v                      # where origin points
git push -u origin feature/retry   # publish a branch (-u remembers the upstream for next time)
git pull                           # fetch and merge the remote's changes into your branch
git fetch origin                   # download without merging
```

A pull request on GitHub asks the maintainers to merge your branch. Lessons 30 and 33 cover forks, rebasing, review
and the whole pull-request lifecycle.

## 8. Working with git from scripts

Every git command accepts `-C <path>` to run as if you were in that directory, which makes scripts independent of
where they're run from:

```bash
git -C ~/PiFromScratch log -1 --format=%s    # subject of the latest commit
git -C ~/PiFromScratch rev-parse --abbrev-ref HEAD   # current branch name
```

`--format` controls output (`%s` subject, `%h` short hash, `%an` author), which is how tools read git's state.

## Practice

Open `prereqs/exercises/p2_git.sh`. Each function receives a repository path as `$1`. The checks create throwaway
repositories in a temporary directory, so nothing touches your own. You'll write functions that:
- report the branch
- make a feature branch with a commit
- read the last commit message
- list files changed since a ref
- discard and unstage changes
- ignore `.env`
- count commits ahead of a branch

```bash
uv run pytest prereqs/tests/test_p2_git.py -v
```

Then commit your P1 and P2 solutions on a branch of your own clone. That's real practice too.

## Key takeaways

- Commits are snapshots; branches are names for commits; `HEAD` is where you are.
- Loop: `status`, `diff`, `add`, `diff --staged`, `commit`, `log`.
- Branch for every change; compare branches with `main..HEAD`.
- `restore` undoes local changes, `revert` undoes published ones; look before destroying anything.
- `.gitignore` your secrets; a committed secret is a leaked secret.

Next: [P3: Python core: functions and data](p3-python-core.md)
