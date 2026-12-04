#!/usr/bin/env bash
# Prerequisite P2: git essentials. Reference solutions.
# Every function receives the path of a git repository as $1 and must work from any current directory
# (use git -C "$1" ... or cd into it inside a subshell).
# Check your own version with: uv run pytest prereqs/tests/test_p2_git.py

# 1. Print the name of the branch that is checked out.
current_branch() {
    git -C "$1" rev-parse --abbrev-ref HEAD
}

# 2. Create and switch to branch $2, write $4 into file $3, and commit it with the message "Add $3".
feature_commit() {
    git -C "$1" switch -c "$2" -q
    printf '%s\n' "$4" > "$1/$3"
    git -C "$1" add "$3"
    git -C "$1" commit -q -m "Add $3"
}

# 3. Print the subject line of the latest commit.
last_message() {
    git -C "$1" log -1 --format=%s
}

# 4. Print the names of files changed between ref $2 and HEAD, one per line, sorted.
changed_since() {
    git -C "$1" diff --name-only "$2" HEAD | sort
}

# 5. Throw away uncommitted changes to file $2 (restore it to the last committed version).
discard_changes() {
    git -C "$1" restore -- "$2"
}

# 6. Make git ignore .env files: add the line .env to .gitignore (creating it if needed)
#    and commit .gitignore with the message "Ignore .env".
ignore_env() {
    echo ".env" >> "$1/.gitignore"
    git -C "$1" add .gitignore
    git -C "$1" commit -q -m "Ignore .env"
}

# 7. Print how many commits are on the current branch but not on branch $2.
commits_ahead() {
    git -C "$1" rev-list --count "$2..HEAD"
}

# 8. Unstage file $2 (keep its changes in the working tree, but remove them from the next commit).
unstage() {
    git -C "$1" restore --staged -- "$2"
}
