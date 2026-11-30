"""Lesson 7: skills with progressive disclosure."""

import json
from pathlib import Path

import pytest

from hermes_lite.skills import SkillError, SkillStore, parse_frontmatter
from hermes_lite.tools.registry import registry

BUNDLED = Path(__file__).parent.parent / "hermes_lite" / "bundled_skills"


def test_create_list_view(tmp_path):
    s = SkillStore(tmp_path)
    s.create("deploy-staging", "Deploy the API to staging", "## Procedure\n1. make deploy", category="devops")
    [skill] = s.list()
    assert (skill.name, skill.category) == ("deploy-staging", "devops")
    assert s.index() == "- deploy-staging: Deploy the API to staging"
    assert "make deploy" in s.view("deploy-staging")


def test_frontmatter_round_trip(tmp_path):
    s = SkillStore(tmp_path)
    s.create("x-y", "desc", "body text")
    meta, body = parse_frontmatter((tmp_path / "skills/x-y/SKILL.md").read_text())
    assert meta["name"] == "x-y" and meta["description"] == "desc" and body.strip() == "body text"


def test_patch_supporting_files_and_delete(tmp_path):
    s = SkillStore(tmp_path)
    s.create("tool", "A tool", "step one")
    s.patch("tool", "step one", "step 1")
    assert "step 1" in s.view("tool")

    s.write_file("tool", "references/api.md", "API notes")
    assert "references/api.md" in s.view("tool")  # level 1 lists supporting files
    assert s.view("tool", "references/api.md") == "API notes"  # level 2 loads one
    with pytest.raises(SkillError):
        s.view("tool", "../../escape.txt")

    s.delete("tool")
    assert s.list() == []


def test_validation(tmp_path):
    s = SkillStore(tmp_path)
    with pytest.raises(SkillError):
        s.create("Bad Name", "d", "b")
    s.create("ok", "d", "b")
    with pytest.raises(SkillError, match="already exists"):
        s.create("ok", "d", "b")


def test_bundled_skills_are_seeded_once(tmp_path):
    s = SkillStore(tmp_path, bundled=BUNDLED)
    names = {k.name for k in s.list()}
    assert {"writing-skills", "python-project-setup"} <= names
    s.delete("writing-skills")
    assert "writing-skills" not in {k.name for k in SkillStore(tmp_path, bundled=BUNDLED).list()}  # not re-seeded


def test_skill_tools(ctx):
    r = json.loads(registry.dispatch("skill_manage", json.dumps(
        {"action": "create", "name": "greet", "description": "Say hi", "content": "Say hi politely"}), ctx))
    assert r["success"]
    assert json.loads(registry.dispatch("skills_list", "{}", ctx)) == [{"name": "greet", "description": "Say hi", "category": "general"}]
    assert "politely" in registry.dispatch("skill_view", '{"name": "greet"}', ctx)
