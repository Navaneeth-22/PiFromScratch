# P1: The terminal and bash

**Time:** about 30 minutes · **Practice:** [`prereqs/exercises/p1_bash.sh`](../../prereqs/exercises/p1_bash.sh) · **Check:** `uv run pytest prereqs/tests/test_p1_bash.py`

Every lesson in this course starts in a terminal: `uv run pytest`, `uv run python -m hermes_lite...`, `git`,
`grep` through a codebase, an API key in an environment variable. The agent you build also runs shell commands
as a tool (lesson 4), so you need to read and judge commands, not just type them. This module covers the 20% of
bash that does 80% of the work.

**Skip test:** if you can write all eight functions in the practice file in 15 minutes, move on to P2.

## 1. Where you are and what's there

```bash
pwd                 # print the working directory
ls -la              # list everything, including hidden files (names starting with .)
cd hermes_lite      # go into a directory; cd .. goes up; cd - goes back; cd alone goes home
```

Paths are **absolute** (`/home/you/PiFromScratch/docs`) or **relative** to where you are (`docs/00-setup.md`,
`../README.md`). `~` is your home directory and `.` is the current directory.

## 2. Files

```bash
mkdir -p notes/day1           # make a directory and any missing parents
cp README.md notes/           # copy; cp -r for directories
mv notes/README.md notes/r.md # move or rename
rm notes/r.md                 # delete: there is no recycle bin. rm -r deletes directories. Read twice before Enter.
cat file.txt                  # print a file; head -n 20 / tail -n 20 for the start or end
less big.log                  # scroll through a file (q to quit, /word to search)
tail -f app.log               # follow a growing log file (Ctrl-C to stop)
```

## 3. Finding things

```bash
grep -rn "def run" hermes_lite      # search recursively, with file names and line numbers
grep -c ERROR app.log               # count matching lines
grep -v DEBUG app.log               # lines that DON'T match
grep -i timeout app.log             # case-insensitive
find . -name "*.py" -type f         # files by name pattern
find . -name "*.py" | wc -l         # ...and count them
```

`grep` takes regular expressions (P5 covers them). Most of the open-source lessons (28–35) depend on finding your
way around a codebase quickly with `grep` and `find`.

## 4. Pipes and redirection

Programs read standard input and write standard output and standard error. You connect them:

```bash
cat words.txt | sort | uniq -c | sort -rn | head -5   # the 5 most common lines
python script.py > out.txt        # stdout to a file (overwrites)
python script.py >> out.txt       # append
python script.py 2> errors.txt    # stderr to a file
python script.py > all.txt 2>&1   # both, to the same file
python script.py > /dev/null      # throw output away
```

Useful filters: `sort` (`-n` numeric, `-r` reverse, `-k2` by column 2), `uniq` (removes *adjacent* duplicates,
so sort first; `-c` counts), `wc -l` (count lines), `tr` (translate characters: `tr 'A-Z' 'a-z'`), `cut -d, -f2`
(column 2 of CSV), `awk '{print $1}'` (first whitespace-separated column).

## 5. Exit codes: how commands report success

Every command exits with a number: 0 means success, anything else means failure. Scripts and CI decide what to do
next based on it.

```bash
uv run pytest -q; echo "exit code: $?"   # $? holds the last exit code
uv run ruff check . && uv run pytest -q  # && runs the second only if the first succeeded
grep -q TODO file.py || echo "no TODOs"  # || runs the second only if the first failed
```

`scripts/check.sh` in this repo starts with `set -euo pipefail`: stop at the first failing command (`-e`), treat
unset variables as errors (`-u`), and fail a pipeline if any part fails (`pipefail`). Use it in your scripts.

## 6. Environment variables

Configuration and secrets reach programs through environment variables. Lesson 0 puts your model provider's key in
one.

```bash
export GROQ_API_KEY=gsk_...         # set for this shell and every program it starts
echo "$GROQ_API_KEY"               # read it (careful: don't paste keys into chats, issues or screenshots)
MODEL=small uv run python app.py   # set only for one command
env | grep MODEL                   # list variables
echo "$PATH"                       # where the shell looks for commands, separated by :
which python                       # which file runs when you type python
```

A `.env` file holds `KEY=value` lines that the program (not the shell) loads. Never commit it: P2 shows how to make
git ignore it. In bash, `${!name}` reads the variable whose *name* is stored in `name`, and `${VAR:-default}` gives a
default when `VAR` is unset or empty.

## 7. Quoting

The shell splits words on spaces and expands `$variables` and `*` globs before the command runs.

```bash
file="my notes.txt"
cat $file        # WRONG: runs cat with two arguments, "my" and "notes.txt"
cat "$file"      # right: double quotes keep it one argument and still expand $file
echo '$HOME'     # single quotes: no expansion at all, prints $HOME literally
```

Rule of thumb: always put variables in double quotes.

## 8. Scripts and functions

```bash
#!/usr/bin/env bash
set -euo pipefail

greet() {               # a function: arguments arrive as $1, $2, ...; "$@" is all of them
    local name=$1       # local keeps the variable inside the function
    echo "hello, $name"
}

if [ -f "README.md" ]; then echo "found"; fi        # -f file exists, -d directory, -n non-empty string, -z empty
for f in docs/*.md; do echo "$f"; done
while read -r line; do echo "> $line"; done < notes.txt
greet "world"
```

Make it executable with `chmod +x script.sh` and run it with `./script.sh`. `chmod 600 .env` makes a file readable
and writable by its owner only, which is what you want for files with secrets.

## 9. Processes

```bash
uv run python -m hermes_lite.server &   # run in the background (& at the end)
jobs                                    # background jobs of this shell
ps aux | grep hermes                    # find a process
kill 12345                              # ask process 12345 to stop (kill -9 forces it)
```

Ctrl-C stops the foreground program, and Ctrl-D ends input (exits a Python prompt). `curl` sends HTTP requests from
the terminal (P7 covers HTTP): `curl -s https://example.com | head`.

## Practice

Open `prereqs/exercises/p1_bash.sh`. Each function has a comment saying what it must print, and a body that prints a
TODO. Replace the bodies, then run:

```bash
uv run pytest prereqs/tests/test_p1_bash.py -v
```

You'll write a file counter, a TODO finder, a word-frequency pipeline, a log error counter, an environment check
with an exit code, a command wrapper that reports failures, a duplicate remover, and an `.env` writer with safe
permissions. Try a function by hand first:

```bash
source prereqs/exercises/p1_bash.sh && count_py_files hermes_lite
```

## Key takeaways

- Know where you are (`pwd`), what's there (`ls -la`), and how to find things (`grep -rn`, `find`).
- Small tools joined with pipes answer most questions about files and logs.
- Exit codes drive automation: `&&`, `||`, `set -euo pipefail`.
- Secrets live in environment variables or `.env` files with mode 600, never in code or git.
- Quote your variables.

Next: [P2: Git essentials](p2-git.md)
