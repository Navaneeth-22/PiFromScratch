"""Skill tools (lesson 7): skills_list, skill_view, skill_manage."""

from __future__ import annotations

from hermes_lite.skills import SkillError
from hermes_lite.tools.registry import ToolContext, registry


def _store(ctx: ToolContext):
    if ctx.skills is None:
        raise SkillError("Skills are disabled.")
    return ctx.skills


@registry.tool(
    "skills_list",
    "skills",
    "List installed skills (name, description, category). Your system prompt already has this "
    "list from session start; call this to see skills created since then.",
    {"type": "object", "properties": {}},
)
def skills_list(ctx: ToolContext) -> list[dict]:
    return [{"name": s.name, "description": s.description, "category": s.category} for s in _store(ctx).list()]


@registry.tool(
    "skill_view",
    "skills",
    "Load a skill's full instructions (SKILL.md). Do this BEFORE starting a task that a skill "
    "covers, and follow it. Pass path to load one of the skill's supporting files.",
    {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Skill name"},
            "path": {"type": "string", "description": "Optional supporting file inside the skill, e.g. references/api.md"},
        },
        "required": ["name"],
    },
)
def skill_view(name: str, ctx: ToolContext, path: str | None = None) -> str:
    try:
        return _store(ctx).view(name, path)
    except SkillError as exc:
        return f"Error: {exc}"


@registry.tool(
    "skill_manage",
    "skills",
    "Create and improve skills: reusable, step-by-step procedures. Create one after you finish a "
    "non-trivial task that took several steps or trial and error and is likely to come up again. "
    "Patch a skill when you find it wrong or incomplete while using it. Actions: create (name, "
    "description, content=markdown body with sections When to Use / Procedure / Pitfalls / "
    "Verification), patch (old_string -> new_string in SKILL.md), edit (content = full new SKILL.md "
    "including frontmatter), write_file (path, content: a supporting file), delete.",
    {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["create", "patch", "edit", "write_file", "delete"]},
            "name": {"type": "string", "description": "Skill name: lowercase-with-hyphens"},
            "description": {"type": "string", "description": "One line: what the skill does and when to use it (create)"},
            "category": {"type": "string", "description": "Optional category, e.g. devops, python, writing (create)"},
            "content": {"type": "string", "description": "Markdown body (create), full SKILL.md (edit), or file content (write_file)"},
            "old_string": {"type": "string", "description": "Exact text to replace (patch)"},
            "new_string": {"type": "string", "description": "Replacement text (patch)"},
            "path": {"type": "string", "description": "Supporting file path inside the skill (write_file)"},
        },
        "required": ["action", "name"],
    },
)
def skill_manage(
    action: str,
    name: str,
    ctx: ToolContext,
    description: str = "",
    category: str = "general",
    content: str = "",
    old_string: str = "",
    new_string: str = "",
    path: str = "",
) -> dict:
    try:
        store = _store(ctx)
        if action == "create":
            store.create(name, description, content, category, author="agent")
        elif action == "patch":
            store.patch(name, old_string, new_string)
        elif action == "edit":
            store.edit(name, content)
        elif action == "write_file":
            store.write_file(name, path, content)
        elif action == "delete":
            store.delete(name)
        else:
            raise SkillError(f"Unknown action {action!r}")
    except SkillError as exc:
        return {"success": False, "error": str(exc)}
    return {"success": True, "message": f"Skill {name!r}: {action} done."}
