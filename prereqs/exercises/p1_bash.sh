#!/usr/bin/env bash
# Prerequisite P1: terminal and bash. Exercises: replace each function body with your commands.
# Check your own version with: uv run pytest prereqs/tests/test_p1_bash.py

# 1. Print how many .py files are under directory $1 (any depth).
count_py_files() {
    echo "TODO: write count_py_files" >&2
    return 99
}

# 2. Print every line containing TODO under directory $1 as path:line:text (grep -rn), sorted.
todo_lines() {
    echo "TODO: write todo_lines" >&2
    return 99
}

# 3. Print the $2 most common lowercase words in file $1 as "count word", most common first.
#    Ties: alphabetical order of the word.
top_words() {
    echo "TODO: write top_words" >&2
    return 99
}

# 4. Print the number of lines in log file $1 that contain ERROR. Print 0 if there are none.
error_count() {
    echo "TODO: write error_count" >&2
    return 99
}

# 5. Print "set" if the environment variable named $1 is non-empty, otherwise print "missing" and return 1.
check_env() {
    echo "TODO: write check_env" >&2
    return 99
}

# 6. Run the command given as arguments. Print "ok" if it succeeded, otherwise "failed (exit N)",
#    and return the command's exit code either way. Hide the command's own output.
safe_run() {
    echo "TODO: write safe_run" >&2
    return 99
}

# 7. Read lines from standard input and print only the unique ones, in first-seen order.
unique_lines() {
    echo "TODO: write unique_lines" >&2
    return 99
}

# 8. Create a file named $1 containing the line KEY=VALUE for each "KEY VALUE" pair given after it,
#    then make the file readable and writable by its owner only (mode 600).
write_env_file() {
    echo "TODO: write write_env_file" >&2
    return 99
}
