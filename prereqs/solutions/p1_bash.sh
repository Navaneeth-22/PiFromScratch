#!/usr/bin/env bash
# Prerequisite P1: terminal and bash. Reference solutions.
# Check your own version with: uv run pytest prereqs/tests/test_p1_bash.py

# 1. Print how many .py files are under directory $1 (any depth).
count_py_files() {
    find "$1" -type f -name '*.py' | wc -l | tr -d ' '
}

# 2. Print every line containing TODO under directory $1 as path:line:text (grep -rn), sorted.
todo_lines() {
    grep -rn 'TODO' "$1" | sort
}

# 3. Print the $2 most common lowercase words in file $1 as "count word", most common first.
#    Ties: alphabetical order of the word.
top_words() {
    tr '[:upper:]' '[:lower:]' < "$1" | tr -cs 'a-z' '\n' | grep -v '^$' | sort | uniq -c \
        | sort -k1,1nr -k2,2 | head -n "$2" | awk '{print $1, $2}'
}

# 4. Print the number of lines in log file $1 that contain ERROR. Print 0 if there are none.
error_count() {
    grep -c 'ERROR' "$1" || true
}

# 5. Print "set" if the environment variable named $1 is non-empty, otherwise print "missing" and return 1.
check_env() {
    if [ -n "${!1:-}" ]; then
        echo "set"
    else
        echo "missing"
        return 1
    fi
}

# 6. Run the command given as arguments. Print "ok" if it succeeded, otherwise "failed (exit N)",
#    and return the command's exit code either way. Hide the command's own output.
safe_run() {
    "$@" > /dev/null 2>&1
    local code=$?
    if [ "$code" -eq 0 ]; then
        echo "ok"
    else
        echo "failed (exit $code)"
    fi
    return "$code"
}

# 7. Read lines from standard input and print only the unique ones, in first-seen order.
unique_lines() {
    awk '!seen[$0]++'
}

# 8. Create a file named $1 containing the line KEY=VALUE for each "KEY VALUE" pair given after it,
#    then make the file readable and writable by its owner only (mode 600).
write_env_file() {
    local file=$1
    shift
    : > "$file"
    while [ "$#" -ge 2 ]; do
        printf '%s=%s\n' "$1" "$2" >> "$file"
        shift 2
    done
    chmod 600 "$file"
}
