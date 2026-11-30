from __future__ import annotations

import pytest

from hermes_lite.agent import AgentCallbacks, AIAgent
from hermes_lite.config import Config
from hermes_lite.memory import MemoryStore
from hermes_lite.sessions import SessionDB
from hermes_lite.skills import SkillStore
from hermes_lite.tools.registry import ToolContext
from tests.fake_llm import FakeLLM


@pytest.fixture
def fake_llm():
    server = FakeLLM().start()
    yield server
    server.stop()


@pytest.fixture
def cfg(tmp_path, fake_llm) -> Config:
    return Config(
        provider="fake",
        base_url=fake_llm.base_url,
        api_key="test",
        model="fake-model",
        home=tmp_path / "home",
        stream=True,
        max_iterations=10,
        context_limit=100_000,
    )


@pytest.fixture
def workdir(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    return d


@pytest.fixture
def stores(cfg):
    return MemoryStore(cfg.home), SkillStore(cfg.home), SessionDB(cfg.home / "state.db")


@pytest.fixture
def ctx(workdir, stores) -> ToolContext:
    memory, skills, sessions = stores
    return ToolContext(cwd=workdir, memory=memory, skills=skills, sessions=sessions)


@pytest.fixture
def make_agent(cfg, stores, workdir):
    """Build an AIAgent wired to the fake LLM. Keyword args override the defaults."""

    def factory(**kwargs) -> AIAgent:
        memory, skills, sessions = stores
        defaults = dict(
            memory=memory,
            skills=skills,
            sessions=sessions,
            cwd=workdir,
            callbacks=AgentCallbacks(),
            background_review=False,  # deterministic: run reviews inline
        )
        defaults.update(kwargs)
        return AIAgent(cfg, **defaults)

    return factory
