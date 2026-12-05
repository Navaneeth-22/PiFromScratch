"""From company chat logs to a supervised fine-tuning set (lesson 65).

Lesson 25 turned the agent's own sessions into training data. A company's data is harder: it's other people's words,
full of their names and contact details, it contains the mistakes staff made as well as the good answers, canned
replies repeat thousands of times, and every example must be traceable back to its source so it can be deleted later.
The steps, in order:

    select        keep conversations worth imitating (resolved, satisfied customer, no escalation)
    secrets       drop any conversation containing a credential; don't try to redact it
    de-identify   replace names, emails and phones with consistent surrogates from a keyed HMAC (Pseudonymizer)
    render        apply the chat template and build the loss mask: train on assistant tokens only (encode)
    length        drop examples over the context budget rather than truncating them
    cap           limit copies of the same canned reply so templates don't dominate (cap_templates)
    split         by customer, so no customer is in both train and test (datasets_eng.group_split)
    pack          bin examples into fixed-length rows to cut padding (pack)
    card          record counts, policies, key id and lineage (dataset_card)

    from hermes_lite.data.sft import build_sft
    examples, report = build_sft(chat_logs(), key=b"...")
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from hermes_lite.data.corpus import AGENTS, RawRecord
from hermes_lite.data.ingest import redact_pii
from hermes_lite.guardrails import find_pii

GENERIC_SYSTEM = "You are Acme's customer support assistant. Answer accurately, briefly and kindly."
SPECIAL = ("<|im_start|>", "<|im_end|>")
# Surrogates come from pools disjoint from real names, so a pseudonym can never be some other real person's name.
SUR_FIRST = ["Avery", "Blake", "Casey", "Devon", "Emery", "Finley", "Harper", "Jordan", "Kai", "Logan", "Morgan",
             "Parker", "Quinn", "Reese", "Rowan", "Skyler", "Taylor", "Wren"]
SUR_LAST = ["Ashford", "Brightwater", "Calloway", "Dunmore", "Ellery", "Fairbanks", "Greystone", "Hollins", "Ivers",
            "Kingsley", "Lockwood", "Merriweather", "Northcott", "Pemberton", "Radcliffe", "Thorne"]
TOKEN = re.compile(r"<\|im_(?:start|end)\|>|\d|[^\W\d]+|[^\w\s]")


@dataclass
class Example:
    id: str
    messages: list[dict[str, str]]
    customer_id: str
    created_at: str
    source_ids: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


# ---- de-identification -----------------------------------------------------------------------------------
class Pseudonymizer:
    """Replace identifiers with consistent surrogates derived from a secret key.

    The same real value always maps to the same surrogate within a dataset (keyed HMAC-SHA256), so a conversation
    still reads naturally and "Priya ... Priya" stays one person. Without the key, surrogates can't be reversed or
    linked to the real values, and rotating the key for each release makes releases unlinkable. Markers like [NAME]
    would be simpler, but a model trained on them learns to write "[NAME]" in its replies.
    """

    def __init__(self, key: bytes) -> None:
        self.key = key
        self.key_id = hashlib.sha256(key).hexdigest()[:12]  # safe to record in the dataset card; the key isn't
        self.counts: Counter[str] = Counter()

    def _h(self, kind: str, value: str) -> int:
        return int.from_bytes(hmac.new(self.key, f"{kind}:{value}".encode(), hashlib.sha256).digest()[:8], "big")

    def name(self, real: str) -> str:
        h = self._h("name", real)
        return f"{SUR_FIRST[h % len(SUR_FIRST)]} {SUR_LAST[(h // len(SUR_FIRST)) % len(SUR_LAST)]}"

    def email(self, real: str) -> str:
        return f"user{self._h('email', real) % 100000:05d}@example.org"

    def phone(self, real: str) -> str:
        return f"+44 20 7946 0{self._h('phone', real) % 1000:03d}"  # 7946 0xxx: the UK range reserved for fiction

    def token(self, kind: str, real: str) -> str:
        return f"{kind}-{self._h(kind, real) % 16**8:08x}"

    def apply(self, text: str, names: Iterable[str] = ()) -> str:
        out, last = [], 0
        for s in find_pii(text):
            if s.kind == "EMAIL":
                rep = self.email(s.text)
            elif s.kind == "PHONE":
                rep = self.phone(s.text)
            elif s.kind == "CARD":
                rep = "[card number removed]"  # never useful to imitate, so removed rather than replaced
            else:
                continue
            out += [text[last:s.start], rep]
            last = s.end
            self.counts[s.kind] += 1
        text = "".join(out) + text[last:]
        for full in sorted(set(names), key=len, reverse=True):
            sur = self.name(full)
            for real_part, sur_part in ((full, sur), (full.split()[0], sur.split()[0])):
                text, n = re.subn(rf"\b{re.escape(real_part)}\b", sur_part, text)
                self.counts["NAME"] += n
        return text


# ---- chat template and loss mask --------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """A stand-in tokenizer: words, punctuation, one token per digit, and the template's special tokens. Real
    tokenizers differ in detail, but most also split numbers into digits, which matters for memorised numbers."""
    return TOKEN.findall(text)


def encode(messages: Sequence[dict[str, str]]) -> tuple[list[str], list[int]]:
    """Render with a ChatML-style template and return (tokens, mask), mask 1 where the loss is computed.

    Only assistant content and its end token are trained on: the model should learn to answer, not to write like the
    customer (whose turns hold most of the personal data), and it must see <|im_end|> to learn when to stop."""
    toks: list[str] = []
    mask: list[int] = []
    for m in messages:
        head = ["<|im_start|>", m["role"], "\n"]
        body = [*tokenize(m["content"]), "<|im_end|>"]
        toks += head + body
        mask += [0] * len(head) + [1 if m["role"] == "assistant" else 0] * len(body)
    return toks, mask


def render_text(messages: Sequence[dict[str, str]]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


# ---- dedup of canned replies, packing ---------------------------------------------------------------------
def reply_key(messages: Sequence[dict[str, str]]) -> str:
    """The first assistant reply with names and greetings stripped: two chats with the same macro get the same key."""
    reply = next(m["content"] for m in messages if m["role"] == "assistant")
    reply = re.sub(r"^Hi [^,]+, ", "", reply)
    reply = re.sub(r" - \w+$", "", reply)
    return reply.lower()


def cap_templates(examples: Sequence[Example], max_per_key: int) -> tuple[list[Example], Counter[str]]:
    seen: Counter[str] = Counter()
    kept = []
    for ex in examples:
        k = reply_key(ex.messages)
        seen[k] += 1
        if seen[k] <= max_per_key:
            kept.append(ex)
    return kept, seen


def pack(lengths: Sequence[int], seq_len: int) -> list[list[int]]:
    """First-fit decreasing: put each example (longest first) in the first row with room. Returns row -> indices.
    Packed rows need an attention mask that stops examples attending to each other (or position ids reset per
    example); without it the model learns from unrelated neighbours."""
    rows: list[list[int]] = []
    room: list[int] = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if lengths[i] > seq_len:
            raise ValueError(f"example {i} is longer than seq_len")
        for r, free in enumerate(room):
            if lengths[i] <= free:
                rows[r].append(i)
                room[r] -= lengths[i]
                break
        else:
            rows.append([i])
            room.append(seq_len - lengths[i])
    return rows


def utilisation(lengths: Sequence[int], rows: int, seq_len: int) -> float:
    return sum(lengths) / (rows * seq_len)


# ---- the pipeline ----------------------------------------------------------------------------------------
@dataclass
class SFTReport:
    counts: dict[str, int] = field(default_factory=dict)
    pii: Counter[str] = field(default_factory=Counter)
    trainable_share: float = 0.0
    placeholder_targets: int = 0  # assistant turns that would contain [NAME]-style markers with marker redaction
    real_names_left: int = 0
    top_template_share_before: float = 0.0
    top_template_share_after: float = 0.0


def build_sft(records: Sequence[RawRecord], key: bytes, max_tokens: int = 128, max_per_template: int = 12,
              min_csat: int = 4) -> tuple[list[Example], SFTReport]:
    rep = SFTReport()
    c = rep.counts
    c["conversations"] = len(records)
    ps = Pseudonymizer(key)
    out: list[Example] = []
    for r in records:
        meta = r.meta
        if meta["escalated"]:
            c["dropped_escalated"] = c.get("dropped_escalated", 0) + 1
            continue
        if meta["csat"] < min_csat:
            c["dropped_low_csat"] = c.get("dropped_low_csat", 0) + 1
            continue
        messages = json.loads(r.raw)
        if any(s.kind == "SECRET" for m in messages for s in find_pii(m["content"])):
            c["dropped_secret"] = c.get("dropped_secret", 0) + 1
            continue
        known = [r.truth["name"], *AGENTS]  # CRM name on the ticket, staff directory for agents
        # what marker-style redaction would have produced, for comparison
        marked = [redact_pii(m["content"], known)[0] for m in messages if m["role"] == "assistant"]
        rep.placeholder_targets += sum("[NAME]" in t for t in marked)
        clean = [{"role": m["role"], "content": ps.apply(m["content"], known)} for m in messages]
        rep.real_names_left += sum(bool(re.search(rf"\b{re.escape(part)}\b", m["content"]))
                                   for m in clean for part in {*r.truth["name"].split(), *r.truth["agent"].split()})
        msgs = [{"role": "system", "content": GENERIC_SYSTEM}, *clean]
        out.append(Example(r.id.replace("chats/", "sft/"), msgs, ps.token("cust", meta["customer_id"]), meta["created_at"],
                           [r.id], {"label": meta["label"], "real_customer_id": meta["customer_id"]}))
    rep.pii = ps.counts
    c["after_selection"] = len(out)
    lengths = [len(encode(e.messages)[0]) for e in out]
    long = [e for e, n in zip(out, lengths, strict=True) if n > max_tokens]
    out = [e for e, n in zip(out, lengths, strict=True) if n <= max_tokens]
    c["dropped_too_long"] = len(long)
    keys = Counter(reply_key(e.messages) for e in out)
    rep.top_template_share_before = keys.most_common(1)[0][1] / len(out)
    out, _ = cap_templates(out, max_per_template)
    c["dropped_template_cap"] = c["after_selection"] - c["dropped_too_long"] - len(out)
    keys = Counter(reply_key(e.messages) for e in out)
    rep.top_template_share_after = keys.most_common(1)[0][1] / len(out)
    c["examples"] = len(out)
    toks = [encode(e.messages) for e in out]
    rep.trainable_share = sum(sum(m) for _, m in toks) / sum(len(t) for t, _ in toks)
    return out, rep


def examples_for(examples: Sequence[Example], real_customer_id: str) -> list[Example]:
    """Lineage in action: every example derived from one customer (for an erasure request)."""
    return [e for e in examples if e.meta.get("real_customer_id") == real_customer_id]


def dataset_card(name: str, version: str, examples: Sequence[Example], report: SFTReport, key_id: str,
                 splits: dict[str, int], source_snapshot: str) -> dict[str, Any]:
    """What a reviewer, a lawyer and the next engineer need to know about a training set."""
    return {
        "name": name, "version": version, "source_snapshot": source_snapshot,
        "intended_use": "SFT of a support assistant; internal use only",
        "selection": "not escalated, csat >= 4, no credentials; first-line support chats only",
        "pii_policy": {"names": "keyed surrogate", "emails": "keyed surrogate", "phones": "keyed surrogate (fiction range)",
                       "cards": "removed", "credentials": "conversation dropped", "customer ids": "keyed token"},
        "pseudonym_key_id": key_id,
        "counts": report.counts, "pii_replaced": dict(report.pii), "splits": splits,
        "template": "ChatML; loss on assistant turns only", "lineage": "each example lists its source chat ids",
        "labels": dict(Counter(e.meta["label"] for e in examples)),
        "known_gaps": ["free-text names not in the CRM or staff directory are not caught",
                       "only satisfied, resolved chats: the model sees few hard cases"],
    }
