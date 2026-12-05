# Lesson 7: Skills

**Code:** [`skills.py`](../hermes_lite/skills.py) · [`tools/skills_tool.py`](../hermes_lite/tools/skills_tool.py) · [`bundled_skills/`](../hermes_lite/bundled_skills/) · **Tests:** `tests/test_skills.py`

Memory stores **facts**. Skills store **procedures**: how to deploy this app, how this team
writes commit messages, how to set up a Python project.

## The format

A skill is a folder with a `SKILL.md` ([agentskills.io](https://agentskills.io) format, shared by
Hermes, Claude Code and others):

```markdown
---
name: deploy-staging
description: Deploy the API to staging and smoke-test it
metadata:
  hermes:
    category: devops
---
## When to Use
## Procedure
1. ...exact commands that worked...
## Pitfalls
## Verification
```

Optional supporting files live beside it: `references/`, `scripts/`, `templates/`.

## Progressive disclosure

The trick that lets an agent carry hundreds of skills:

```
level 0  system prompt     "- deploy-staging: Deploy the API to staging and smoke-test it"   (one line each)
level 1  skill_view(name)  → full SKILL.md, plus a list of its supporting files
level 2  skill_view(name, path="references/api.md")  → one supporting file
```

The model pays for the full text only when a task needs it.

Skills also become **slash commands**: `/python-project-setup make a CLI called todo` loads the
skill into the message for you (`cli.py: expand_skill_command`).

## Agents that write their own skills

`skill_manage` lets the agent `create`, `patch`, `edit`, `write_file` and `delete` skills. After
working out a fiddly procedure (three failed attempts, then success), it can save the version
that worked. Next time, it loads the skill instead of rediscovering it. When a skill turns out
wrong, the agent patches it. This is half of Hermes's learning loop; lesson 9 makes it automatic.

The bundled `writing-skills` skill is a skill about writing skills: the agent reads it before
creating one, which keeps quality consistent.

Safety details in `skills.py`: names are validated, `skill_view(path=...)` can't escape the skill
folder (`../../etc/passwd` is refused), and descriptions are capped because they're in every prompt.

## Exercises

1. Walk the agent through something specific to you (your git commit style, say), then ask it to
   "save that as a skill". `/new`, and check it's in the system prompt's skill list.
2. Add `platforms: [linux]` frontmatter support: hide skills that don't match `platform.system()`.
3. Add a `/learn <url or path>` command that asks the agent to read a source and author a skill
   from it.

Next: [Lesson 8: Sessions and search](08-sessions.md)
