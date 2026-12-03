"""Lesson 48: prompt engineering and prompt management."""

from __future__ import annotations

import pytest

from hermes_lite.datasets import DESCRIPTIONS, LABELS, split, support_tickets
from hermes_lite.prompts import (
    FewShotSelector,
    InContextModel,
    PromptError,
    PromptRegistry,
    PromptTemplate,
    evaluate_prompt,
    parse_label,
    render_classifier,
    search_fewshot,
)


@pytest.fixture(scope="module")
def data():
    return split(support_tickets(300), (0.6, 0.2, 0.2))


def test_template_rejects_missing_and_unexpected_variables():
    t = PromptTemplate("greet", 1, "Hello {name}, about {topic}.")
    assert t.variables == {"name", "topic"}
    assert t.render(name="Ada", topic="tea") == "Hello Ada, about tea."
    with pytest.raises(PromptError, match="missing"):
        t.render(name="Ada")
    with pytest.raises(PromptError, match="unexpected"):
        t.render(name="Ada", topic="tea", tpoic="typo")


def test_sha_changes_with_any_text_change():
    a, b = PromptTemplate("p", 1, "Answer briefly."), PromptTemplate("p", 1, "Answer briefly!")
    assert a.sha != b.sha and len(a.sha) == 10


def test_registry_loads_library_pins_versions_and_diffs():
    reg = PromptRegistry.from_dir()
    assert reg.versions("intent_classifier") == [1, 2, 3, 4]
    assert reg.get("intent_classifier").version == 4  # latest
    assert reg.get("intent_classifier", 2).id == "intent_classifier@v2"
    assert "+Answer with only the intent name" in reg.diff("intent_classifier", 2, 3)
    with pytest.raises(PromptError):
        reg.get("intent_classifier", 9)


def test_published_versions_are_immutable():
    reg = PromptRegistry()
    reg.register(PromptTemplate("p", 1, "a"))
    reg.register(PromptTemplate("p", 1, "a"))  # re-registering identical text is fine
    with pytest.raises(PromptError, match="immutable"):
        reg.register(PromptTemplate("p", 1, "b"))


def test_parse_label_strict_vs_lenient():
    assert parse_label("billing", LABELS) == "billing"
    assert parse_label("The intent of this ticket is billing.", LABELS) is None
    assert parse_label("The intent of this ticket is billing.", LABELS, strict=False) == "billing"
    assert parse_label("billing or shipping", LABELS, strict=False) is None  # ambiguous


def test_format_instruction_removes_parse_failures(data):
    _, _, test = data
    reg, model = PromptRegistry.from_dir(), InContextModel()
    v2 = evaluate_prompt(model, reg.get("intent_classifier", 2), test, LABELS, DESCRIPTIONS)
    v3 = evaluate_prompt(model, reg.get("intent_classifier", 3), test, LABELS, DESCRIPTIONS)
    assert v2.parse_failures == 1.0 and v3.parse_failures == 0.0


def test_label_descriptions_beat_bare_labels(data):
    _, _, test = data
    reg, model = PromptRegistry.from_dir(), InContextModel()
    v1 = evaluate_prompt(model, reg.get("intent_classifier", 1), test, LABELS, DESCRIPTIONS, strict=False)
    v2 = evaluate_prompt(model, reg.get("intent_classifier", 2), test, LABELS, DESCRIPTIONS, strict=False)
    assert v2.accuracy > v1.accuracy + 0.2


def test_similar_examples_beat_random_examples(data):
    train, _, test = data
    t4, model = PromptRegistry.from_dir().get("intent_classifier", 4), InContextModel()
    rand = evaluate_prompt(model, t4, test, LABELS, DESCRIPTIONS, selector=FewShotSelector(train, k=3, strategy="random"))
    sim = evaluate_prompt(model, t4, test, LABELS, DESCRIPTIONS, selector=FewShotSelector(train, k=3, strategy="similar"))
    assert sim.accuracy > rand.accuracy and sim.avg_prompt_tokens > 0


def test_selector_strategies_return_k_examples():
    pool = support_tickets(100)
    q = "I was charged twice for my order 1234."
    for strategy in ("random", "similar", "mmr", "balanced"):
        assert len(FewShotSelector(pool, k=4, strategy=strategy).select(q)) == 4
    balanced = FewShotSelector(pool, k=5, strategy="balanced").select(q)
    assert len({lab for _, lab in balanced}) == 5  # one per class
    assert FewShotSelector(pool, k=0).select(q) == []
    with pytest.raises(ValueError):
        FewShotSelector(pool, k=2, strategy="psychic").select(q)


def test_render_classifier_fills_only_what_the_template_uses():
    reg = PromptRegistry.from_dir()
    p1 = render_classifier(reg.get("intent_classifier", 1), "hi", LABELS, DESCRIPTIONS)
    p4 = render_classifier(reg.get("intent_classifier", 4), "hi", LABELS, DESCRIPTIONS, [("x", "billing")])
    assert "- billing\n" in p1 and "charges" not in p1
    assert "Ticket: x\nIntent: billing" in p4 and p4.rstrip().endswith("Ticket: hi\nIntent:")


def test_search_fewshot_returns_ranked_candidates(data):
    train, dev, _ = data
    t4 = PromptRegistry.from_dir().get("intent_classifier", 4)
    ranked = search_fewshot(InContextModel(), t4, train, dev[:20], LABELS, DESCRIPTIONS, candidates=5, k=3)
    accs = [a for a, _ in ranked]
    assert len(ranked) == 5 and accs == sorted(accs, reverse=True) and len(ranked[0][1]) == 3


def test_held_out_templates_share_no_phrasing():
    a = {t for t, _ in support_tickets(300, templates=(0, 6))}
    b = support_tickets(100, seed=1, templates=(6, 8))
    assert all(t not in a for t, _ in b)
