---
name: writing-skills
description: How to write a good SKILL.md - read this before creating or rewriting a skill
version: 1.0.0
metadata:
  hermes:
    category: meta
---

# Writing Skills

## When to Use
Before calling `skill_manage` with action `create` or `edit`.

## Procedure
1. Pick a short, specific name: lowercase-with-hyphens, e.g. `deploy-staging`, not `deployment-stuff`.
2. Write a one-line description that says WHAT it does and WHEN to use it. It is shown in every
   system prompt, so it must be enough to decide whether to load the skill.
3. Body sections, in this order:
   - **When to Use**: trigger conditions.
   - **Procedure**: numbered steps with the exact commands, paths and flags that worked.
   - **Pitfalls**: what went wrong last time and how it was fixed.
   - **Verification**: how to confirm the task succeeded.
4. Keep it under ~150 lines. Put long reference material in `references/<topic>.md` with
   `skill_manage` action `write_file`, and mention the file in the body.

## Pitfalls
- Don't invent commands you haven't seen work. A skill is a record of what worked.
- Don't store secrets (keys, passwords) in skills.
- One skill per procedure. If a skill grows two unrelated procedures, split it.

## Verification
`skill_view` the new skill and check the frontmatter parsed (name and description show up in `skills_list`).
