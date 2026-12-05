#!/usr/bin/env bash
# Prerequisite P2: git essentials. Exercises: replace each function body with your commands.
# Every function receives the path of a git repository as $1 and must work from any current directory
# (use git -C "$1" ... or cd into it inside a subshell).
# Check your own version with: uv run pytest prereqs/tests/test_p2_git.py

# 1. Print the name of the branch that is checked out.
current_branch() {
    echo "TODO: write current_branch" >&2
    return 99
}

# 2. Create and switch to branch $2, write $4 into file $3, and commit it with the message "Add $3".
feature_commit() {
    echo "TODO: write feature_commit" >&2
    return 99
}

# 3. Print the subject line of the latest commit.
last_message() {
    echo "TODO: write last_message" >&2
    return 99
}

# 4. Print the names of files changed between ref $2 and HEAD, one per line, sorted.
changed_since() {
    echo "TODO: write changed_since" >&2
    return 99
}

# 5. Throw away uncommitted changes to file $2 (restore it to the last committed version).
discard_changes() {
    echo "TODO: write discard_changes" >&2
    return 99
}

# 6. Make git ignore .env files: add the line .env to .gitignore (creating it if needed)
#    and commit .gitignore with the message "Ignore .env".
ignore_env() {
    echo "TODO: write ignore_env" >&2
    return 99
}

# 7. Print how many commits are on the current branch but not on branch $2.
commits_ahead() {
    echo "TODO: write commits_ahead" >&2
    return 99
}

# 8. Unstage file $2 (keep its changes in the working tree, but remove them from the next commit).
unstage() {
    echo "TODO: write unstage" >&2
    return 99
}
