# Notes for Claude

This repository is a course (Hermes Lite). The student builds a **capstone project after each of
parts 1-13**, in their own separate repositories. Specs: `docs/capstones/NN-*.md`. Part 14 (forward
deployed engineering) ends with lesson 86's Harbor Mutual engagement, `docs/86-capstone-engagement.md`:
review it with the same process, using that lesson's deliverables table and rubric as the spec.

## Capstone requests: review, help, design check-in, pre-review
When the student asks for a capstone review, help when stuck, a design check-in, a milestone
check-in, or a PR pre-review (capstone 7):

1. Read `docs/capstones/REVIEWING.md` and follow it exactly. It defines the process, the hint
   ladder, severities, the scoring rubric and the report format.
2. Read the capstone's spec (`docs/capstones/NN-*.md`) and the general rubric in
   `docs/capstones/README.md`.
3. Attach their capstone repository with the `add_repo` tool (owner/repo from the link they give),
   then clone it at the commit or branch they name. Run their code; don't review from reading alone.
4. **Don't write their solution code.** Use the hint ladder: the lowest rung that unblocks them.
   Write code only when they say "show me", or for environment, tooling and plumbing problems.
   Don't commit to their capstone repository unless they ask.
5. After a full review or re-review, save the report to `progress/reviews/capstone-NN-review-K.md`
   and update the table in `progress/README.md`, then commit and push on the session's branch.
6. Be honest in scoring. A Pass must mean the work is solid.

## Course code
- `hermes_lite/` is the reference implementation; lessons are in `docs/`.
- Run everything CI runs with `./scripts/check.sh` (ruff, mypy, pytest; no API key needed).
- The course website is `site/` (`index.html` + `course.json`); it's published as an artifact,
  with lesson files under `lessons/`, `interview/`, `guides/` and `capstones/`.
