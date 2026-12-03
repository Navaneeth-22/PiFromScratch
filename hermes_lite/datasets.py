"""A small, deterministic labelled dataset: customer-support tickets by intent (Part 9).

Lessons 48, 52 and 53 need labelled text to measure prompts, experiments and
classifiers on, offline and reproducibly. Real ticket data is private, so this
generates realistic-looking tickets from templates, with the things that make
real data hard: overlapping vocabulary between classes ("charged" appears in
cancellation tickets too), distracting sentences from other topics, varied
openers and lengths, and uneven class sizes.

    from hermes_lite.datasets import support_tickets, split
    data = support_tickets(600)            # [(text, label), ...]
    train, val, test = split(data, (0.6, 0.2, 0.2))
"""

from __future__ import annotations

import random

LABELS = ["billing", "technical", "account", "shipping", "cancellation"]

# How a careful prompt writer would describe each class (lesson 48 compares bare labels with these).
DESCRIPTIONS = {
    "billing": "charges, refunds, invoices, receipts, payment cards, prices, being billed twice",
    "technical": "errors, crashes, bugs, the app or website not loading, slow sync, broken features after an update",
    "account": "passwords, signing in, two-factor codes, changing email or username, locked accounts, profile settings",
    "shipping": "deliveries, packages, tracking numbers, couriers, late or damaged parcels, delivery addresses",
    "cancellation": "cancelling or ending a subscription or plan, closing the account, stopping renewals",
}

_CORE = {
    "billing": [
        "I was charged twice for my order {n}", "my invoice for {month} shows the wrong amount",
        "I need a refund for order {n}", "the payment on my card failed but the money left my account",
        "can you send me a receipt for {month}", "why did the price go up on my last bill",
        "there is an extra fee on my statement I don't recognise", "my discount code was not applied at checkout",
    ],
    "technical": [
        "the app crashes every time I open it", "I get error {code} when I try to upload a file",
        "the website keeps loading forever", "since the update the export button does nothing",
        "sync between my phone and laptop is very slow", "the dashboard shows a blank screen",
        "notifications stopped working after the last update", "the search returns no results even for exact names",
    ],
    "account": [
        "I forgot my password and the reset email never arrives", "I can't sign in, it says my account is locked",
        "how do I change the email address on my profile", "the two-factor code is always rejected",
        "I want to change my username", "someone else may have logged into my account",
        "I lost access to the phone number used for verification", "please update the name on my profile",
    ],
    "shipping": [
        "my package {n} has not arrived yet", "the tracking number shows no updates for a week",
        "the courier left my parcel at the wrong address", "the box arrived damaged",
        "can I change the delivery address for order {n}", "delivery was promised for {month} but nothing came",
        "only half of my order {n} was delivered", "the driver said the address does not exist",
    ],
    "cancellation": [
        "please cancel my subscription", "I want to close my account and stop all renewals",
        "how do I end my plan before the next billing date", "stop renewing my membership",
        "I'd like to cancel order {n} before it ships", "terminate my contract at the end of {month}",
        "unsubscribe me from the premium plan", "I no longer need the service, please cancel it",
    ],
}

# Sentences that mention another topic in passing: the overlap that confuses keyword matching.
_DISTRACTORS = {
    "billing": ["I paid with my usual card.", "I was charged {amount} last month.", "my invoice is fine otherwise."],
    "technical": ["the app was working fine yesterday.", "I'm using the latest version of the app.", "I already restarted my phone."],
    "account": ["I'm signed in on my laptop.", "my email address is the same as before.", "I've had this account for years."],
    "shipping": ["my last delivery was on time.", "I ordered it two weeks ago.", "I live in an apartment building."],
    "cancellation": ["I was thinking about cancelling anyway.", "I've been a subscriber for a long time.", "I might end my plan next year."],
}

_OPENERS = ["", "Hi,", "Hello,", "Hello team,", "Urgent:", "Quick question:", "Good morning,", "Hey there,"]
_CLOSERS = ["", "Thanks.", "Please help.", "Thanks in advance!", "This is really frustrating.", "Regards, Sam"]
_MONTHS = ["January", "March", "May", "July", "September", "November"]
_WEIGHTS = {"billing": 0.28, "technical": 0.24, "account": 0.2, "shipping": 0.16, "cancellation": 0.12}


def support_tickets(n: int = 600, seed: int = 0, distractor_rate: float = 0.35,
                    templates: tuple[int, int] = (0, 8)) -> list[tuple[str, str]]:
    """n tickets as (text, label). Same arguments always give the same data.

    `templates` picks which of the 8 core phrasings per class to use: (0, 6) and (6, 8) give two
    datasets that share no phrasing, to test how a prompt or model does on wording it has never seen.
    """
    rng = random.Random(seed)
    lo, hi = templates
    out = []
    for _ in range(n):
        label = rng.choices(LABELS, weights=[_WEIGHTS[x] for x in LABELS])[0]
        core = rng.choice(_CORE[label][lo:hi]).format(n=rng.randint(1000, 9999), month=rng.choice(_MONTHS),
                                               code=rng.choice(["500", "E42", "403", "0x1F"]))
        parts = [rng.choice(_OPENERS), core[0].upper() + core[1:] + "."]
        if rng.random() < distractor_rate:
            other = rng.choice([x for x in LABELS if x != label])
            d = rng.choice(_DISTRACTORS[other]).format(amount=f"${rng.randint(5, 99)}")
            parts.insert(rng.choice([1, 2]), d[0].upper() + d[1:])
        parts.append(rng.choice(_CLOSERS))
        out.append((" ".join(p for p in parts if p), label))
    return out


def split(data: list, fractions: tuple[float, ...] = (0.6, 0.2, 0.2), seed: int = 0) -> list[list]:
    """Shuffle once, then cut into consecutive parts (e.g. train/val/test). No item is in two parts."""
    items = list(data)
    random.Random(seed).shuffle(items)
    cuts, total, out = [], 0.0, []
    for f in fractions[:-1]:
        total += f
        cuts.append(round(total * len(items)))
    start = 0
    for c in [*cuts, len(items)]:
        out.append(items[start:c])
        start = c
    return out
