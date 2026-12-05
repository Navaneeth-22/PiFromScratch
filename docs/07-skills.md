# Lesson 7: Skills

**Code:** [`skills.py`](../hermes_lite/skills.py) · [`tools/skills_tool.py`](../hermes_lite/tools/skills_tool.py) · [`bundled_skills/`](../hermes_lite/bundled_skills/) · **Tests:** `tests/test_skills.py`

Memory (lesson 6) stores **facts**: "the user prefers pytest". Skills store **procedures**: how to
deploy this app, how this team writes commit messages, how to set up a Python project with the
exact tools you like. This lesson builds procedural memory that scales to hundreds of skills
without filling the context window, and that the agent can write and fix for itself.

## What you'll learn

- Why procedures need a different home from facts.
- The `SKILL.md` format and what makes a skill good.
- Progressive disclosure: how an agent can "know" hundreds of skills for a few tokens each.
- How skills are created, patched and validated, and how the agent writes its own.
- How skills become slash commands.
- The safety concerns of letting an agent load and edit instructions.

## 1. Why procedures need their own place

Suppose you spend twenty minutes with the agent working out how to deploy to staging: the right
AWS profile, a migration step that must run first, a health-check URL, a flag that's needed on
ARM machines. Where should that knowledge go?

- **Not memory.** A deploy procedure is 40 lines. Memory has ~2,000 characters for *everything*,
  and it's injected into every prompt, including the 95% of sessions that have nothing to do with
  deploying.
- **Not the session history.** It's gone after the session (lesson 8 can search it, but a
  search hit is a messy transcript with three failed attempts, not a clean procedure).

A procedure needs to be **stored in full, loaded only when relevant, and kept in its corrected
form**. That's a skill.

## 2. The format

A skill is a folder containing a `SKILL.md` in the [agentskills.io](https://agentskills.io)
format, shared by Hermes, Claude Code and other harnesses:

```markdown
---
name: deploy-staging
description: Deploy the API to staging and smoke-test it. Use when asked to deploy or ship to staging.
version: 1.0.0
metadata:
  hermes:
    category: devops
---
## When to Use
When the user asks to deploy, ship or release to staging.

## Procedure
1. `export AWS_PROFILE=staging` (the default profile points at prod!)
2. `make migrate ENV=staging` (must run before the deploy, or the new code crashes on start)
3. `make deploy ENV=staging` (on Apple Silicon add `PLATFORM=linux/amd64`)

## Pitfalls
- A 502 for ~60 s after deploy is normal while the load balancer drains.

## Verification
`curl -fsS https://staging.example.com/healthz` returns `{"status":"ok"}`.
```

The parts and why each exists:

| Part | Purpose |
|---|---|
| `name` | identifier; lowercase-with-hyphens, validated by `NAME_RE` |
| `description` | **the most important line**: shown in every system prompt, it's all the model sees when deciding whether to load the skill. Say *what* and *when*. |
| When to Use | trigger conditions, for when the description is ambiguous |
| Procedure | numbered steps with the exact commands that worked |
| Pitfalls | what went wrong before; this is often the most valuable section |
| Verification | how to know it worked, so the agent checks instead of assuming |

Optional supporting files live beside `SKILL.md`: `references/` (long docs), `scripts/` (helpers
the procedure runs), `templates/` (files to copy). Parsing is simple: `parse_frontmatter` splits
the YAML between the `---` lines from the markdown body, and `yaml.safe_load` (never `yaml.load`,
which can construct arbitrary Python objects) reads the metadata.

## 3. Progressive disclosure

This is the idea that lets an agent carry hundreds of skills:

```
level 0  system prompt     "- deploy-staging: Deploy the API to staging and smoke-test it"   one line each
level 1  skill_view(name)  → the full SKILL.md, plus a list of its supporting files        on demand
level 2  skill_view(name, path="references/api.md")  → one supporting file                  on demand
```

The arithmetic: a description line is ~20-40 tokens, so 100 skills cost a few thousand tokens in
the system prompt. Loading all 100 full skills would cost 100× more on every request, mostly for
procedures irrelevant to the current task. With progressive disclosure the model pays for a
skill's full text only when a task needs it, and pays for a reference document only when the
procedure needs *that*.

Level 0 is built once per session by `SkillStore.index()` and frozen into the system prompt
(lesson 5's caching rule again). Level 1 is the `skill_view` tool:

```python
def view(self, name, path=None):
    skill = self.get(name)
    if path is None:
        extra = sorted(str(p.relative_to(skill.path)) for p in skill.path.rglob("*")
                       if p.is_file() and p.name != "SKILL.md")
        text = skill.file.read_text()
        if extra:
            text += "\n\n[Supporting files - load with skill_view(name, path)]:\n" + "\n".join(f"- {e}" for e in extra)
        return text
    ...
```

Notice the footer: level 1 *advertises* level 2. The model learns that `references/api.md` exists
without paying for its content, the same "tell the model how to get more" pattern as `read_file`'s
paging footer in lesson 4.

The system prompt's skills guidance closes the loop: *"Before starting a task, check whether a
skill below covers it; if so, load it with `skill_view` and follow it."* Without that sentence,
models often ignore the index entirely.

This same pattern appears across AI engineering: tool search over large tool catalogues, RAG
over documents (lesson 17), and MCP servers that list resources before reading them (lesson 23).
Show a cheap summary, load the expensive detail on demand.

## 4. Writing and improving skills: `skill_manage`

The agent manages skills through one tool with five actions:

| Action | Arguments | Use |
|---|---|---|
| `create` | name, description, content (body), category | save a new procedure |
| `patch` | old_string → new_string | fix one part (must match exactly once) |
| `edit` | content (full SKILL.md) | rewrite a skill completely |
| `write_file` | path, content | add a supporting file under the skill folder |
| `delete` | | remove the skill |

Validation in `SkillStore.create` keeps the library tidy:

```python
if not NAME_RE.match(name):                  # ^[a-z0-9][a-z0-9-]{0,63}$
    raise SkillError("Skill names are lowercase letters, digits and hyphens, e.g. 'deploy-staging'.")
if len(description) > 200:
    raise SkillError("Keep the description under 200 characters; it is shown in every system prompt.")
if folder.exists():
    raise SkillError(f"Skill {name!r} already exists. Use action='patch' or 'edit' to change it.")
```

Each error explains the rule and how to comply. The name rule also has a safety role: a name like
`../../etc` can never become a folder path.

### Agents that write their own skills

Here's the important part. After working out a fiddly procedure (three failed attempts, then
success), the agent can save **the version that worked**. Next time a similar task comes up, it
sees the skill in its index, loads it, and gets it right first time instead of rediscovering it.
When a skill turns out to be wrong or outdated (the deploy command changed), the agent patches it
while using it. The tool description prompts both behaviours: "Create one after you finish a
non-trivial task that took several steps or trial and error... Patch a skill when you find it
wrong or incomplete while using it."

This is half of Hermes's **learning loop**: experience becomes reusable procedure. Lesson 9 makes
it automatic with a background reviewer, so the agent doesn't have to remember to do it.

A skill is "a record of what worked", and that's the main quality risk: a model may save a
procedure it *thinks* works, including commands it never ran. The bundled `writing-skills` skill
(a skill about writing skills) addresses this. The agent reads it before creating one, and it says
"Don't invent commands you haven't seen work", prescribes the section structure, and caps length
at ~150 lines with long material moved to `references/`. Using a skill to standardise skill
writing is a neat example of procedural memory improving itself.

### Bundled skills

On first run, `SkillStore` copies the skills in `hermes_lite/bundled_skills/` into
`~/.hermes-lite/skills/` and drops a `.seeded` marker so it never re-copies (and never overwrites
your edits). From then on, they're yours to modify like any other skill.

## 5. Skills as slash commands

Every skill doubles as a command in the CLI:

```
> /python-project-setup make a CLI called todo
```

`expand_skill_command` in `cli.py` turns that into a message containing the full skill:

```python
return f'[The user invoked the "{name}" skill. Follow it.]\n\n{body}\n\n---\nTask: {task}'
```

This skips level 0 entirely: the user already knows which skill applies, so the agent doesn't
have to guess. It's also a reliable way to use skills with smaller models that tend to ignore
the skill index.

## 6. Safety

Skills are instructions the agent follows, which makes them a powerful attack surface:

- **Path traversal.** `skill_view(name, path="../../.ssh/id_rsa")` must not read outside the
  skill folder. Both `view` and `write_file` resolve the path and check `is_relative_to` the
  skill's folder before touching it. `write_file` also refuses to overwrite `SKILL.md`, which has
  its own validated actions.
- **Prompt budget.** Descriptions are capped at 200 characters because every one of them is in
  every system prompt.
- **Untrusted skills.** A skill downloaded from the internet is code-adjacent: it can tell the
  agent to run any command. Treat third-party skills like third-party scripts and read them
  before installing. A skill written by the agent after reading a malicious web page is the
  procedural version of the memory poisoning from lesson 6.
- **Concurrency.** A lock serialises writes because the background reviewer (lesson 9) may
  create or patch skills from another thread.

## Key takeaways

- Facts go in memory; procedures go in skills, stored in full and loaded on demand.
- The `description` line decides whether a skill is ever used: write it for the model.
- Progressive disclosure (index → skill → supporting file) makes hundreds of skills affordable.
- An agent that can create and patch its own skills turns experience into reusable procedure.
- Validate names and paths, cap prompt-visible text, and treat skills as executable instructions.

## Exercises

1. Walk the agent through something specific to you (your git commit style, say), then ask it to
   "save that as a skill". `/new`, and check it's in the system prompt's skill list. Read the
   `SKILL.md` it wrote: did it follow `writing-skills`?
2. Add `platforms: [linux]` frontmatter support: hide skills that don't match
   `platform.system()` from the index.
3. Add a `/learn <url or path>` command that asks the agent to read a source and author a skill
   from it.
4. Install 50 dummy skills and measure the system prompt's size in characters. At what point
   would you replace the flat index with a `skills_search` tool?
5. Write a test proving `skill_view(name, path="../other-skill/SKILL.md")` is refused.

Next: [Lesson 8: Sessions and search](08-sessions.md)
