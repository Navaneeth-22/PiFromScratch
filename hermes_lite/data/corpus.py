"""A deterministic stand-in for a company's messy internal data (Parts 10 and 13).

Real company data is private, so the lessons need something with the same problems, generated reproducibly:

    help centre   HTML pages with navigation, cookie banners and footers repeated on every page; some pages
                  copied to a second URL with small edits (near-duplicates); a few empty or nav-only pages
    tickets       customer tickets (from datasets.support_tickets) with names, emails, phone numbers and card
                  numbers mixed in, an agent's reply, a customer id and a date; some customers write many tickets
    junk          log dumps, encoding garbage and placeholder pages that a quality filter should drop
    chats         support chat transcripts (chat_logs) for building a fine-tuning set in Part 11: customer and agent
                  names, contact details and card numbers in the text, the odd leaked API key, wrong answers with low
                  satisfaction scores, escalations, and canned replies that repeat across conversations

Every record carries ground truth (``truth``: is it junk, which page is it a near-copy of, which PII it contains)
so pipeline stages can be *measured*, not just run.

    from hermes_lite.data.corpus import company_corpus
    records = company_corpus(seed=0)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from hermes_lite.datasets import support_tickets


@dataclass
class RawRecord:
    id: str  # stable source id, e.g. "help/refunds" or "tickets/T-1042"
    source: str  # help | tickets | junk
    raw: str  # HTML for help pages, plain text otherwise
    meta: dict[str, Any] = field(default_factory=dict)
    truth: dict[str, Any] = field(default_factory=dict)


TOPICS = {
    "refunds": ("Refunds and returns", ["billing"],
                ["You can request a refund within 30 days of purchase from the Orders page.",
                 "Refunds go back to the original payment method and take 5 to 10 business days to appear.",
                 "Digital products can be refunded only if they have not been downloaded.",
                 "If you were charged twice, contact support with both transaction ids and we refund the duplicate.",
                 "Shipping fees are refunded only when the item arrived damaged or was not what you ordered."]),
    "password-reset": ("Resetting your password", ["public"],
                       ["Use the Forgot password link on the sign-in page to get a reset email.",
                        "Reset links expire after 60 minutes, so request a new one if yours has expired.",
                        "If the email does not arrive, check your spam folder and that the address is correct.",
                        "Accounts locked after five failed attempts unlock automatically after 30 minutes.",
                        "Support staff will never ask for your password by email or phone."]),
    "two-factor": ("Two-factor authentication", ["public"],
                   ["Two-factor authentication adds a six-digit code from an authenticator app at sign-in.",
                    "Codes are time based, so check that the clock on your phone is set automatically.",
                    "Save your recovery codes when you enable two-factor; each code works once.",
                    "If you lose your phone, sign in with a recovery code and set up a new device.",
                    "Administrators can require two-factor for every member of a workspace."]),
    "shipping-times": ("Shipping times and tracking", ["public"],
                       ["Standard shipping takes 3 to 5 business days within the country.",
                        "Express orders placed before 2 pm ship the same day.",
                        "A tracking number is emailed when the parcel leaves the warehouse.",
                        "Tracking can take 24 hours to show the first scan after the email arrives.",
                        "Parcels marked delivered but missing should be reported within 7 days."]),
    "cancel-plan": ("Cancelling a subscription", ["billing"],
                    ["You can cancel your plan at any time from Settings, then Billing.",
                     "Cancelling stops the next renewal; you keep access until the end of the paid period.",
                     "Annual plans cancelled in the first 14 days are refunded in full.",
                     "Deleting your account also cancels the subscription and cannot be undone.",
                     "Teams on invoiced billing cancel through their account manager."]),
    "api-limits": ("API rate limits", ["eng"],
                   ["The API allows 600 requests per minute per workspace by default.",
                    "Requests over the limit receive HTTP 429 with a Retry-After header.",
                    "Use exponential backoff with jitter when retrying rate-limited requests.",
                    "Enterprise workspaces can request higher limits through support.",
                    "Bulk endpoints accept up to 100 items per request and count as one request."]),
    "sso-setup": ("Setting up single sign-on", ["eng", "it-admin"],
                  ["Single sign-on supports SAML 2.0 and OpenID Connect identity providers.",
                   "Upload your identity provider's metadata file under Settings, then Security.",
                   "Test the connection with one admin account before enforcing SSO for everyone.",
                   "Users provisioned through SCIM are deactivated when removed from the identity provider.",
                   "Keep one break-glass admin account that can sign in without SSO."]),
    "data-export": ("Exporting your data", ["public"],
                    ["Workspace owners can export all data as JSON from Settings, then Export.",
                     "Exports are prepared in the background and a download link is emailed.",
                     "Download links expire after 7 days for security reasons.",
                     "Exports include files, comments and history but not integration secrets.",
                     "Large workspaces may receive the export split into several archives."]),
    "incident-runbook": ("Incident response runbook", ["eng", "oncall"],
                         ["Page the on-call engineer through the incident tool, never by direct message.",
                          "Declare an incident when customer-facing error rates exceed 2 percent for 5 minutes.",
                          "The incident commander owns communication; responders own the fix.",
                          "Post a status page update within 15 minutes of declaring an incident.",
                          "Every incident gets a blameless review within five business days."]),
    "pricing": ("Plans and pricing", ["public"],
                ["The Starter plan is free for up to three members.",
                 "The Team plan costs 12 dollars per member per month, billed annually.",
                 "The Business plan adds SSO, audit logs and priority support.",
                 "Non-profits receive a 50 percent discount on any paid plan.",
                 "Prices exclude VAT, which is added at checkout where it applies."]),
}

NAV = "<nav><a href='/'>Home</a> | <a href='/help'>Help Centre</a> | <a href='/status'>Status</a> | <a href='/contact'>Contact us</a></nav>"
BANNER = "<div class='cookie'>We use cookies to improve your experience. By continuing you accept our cookie policy.</div>"
FOOTER = ("<footer><p>Copyright 2026 Acme Software Ltd. All rights reserved.</p>"
          "<p>Was this article helpful? Yes / No</p><p>Still need help? Contact support 24/7.</p></footer>")
NAMES = ["Priya Natarajan", "Tom Becker", "Ana Souza", "Kenji Watanabe", "Fatima Zahra", "Liam O'Connor",
         "Mei Chen", "Oluwaseun Adeyemi", "Sofia Rossi", "Daniel Kim"]
REPLIES = {
    "billing": "Thanks for reaching out. I've refunded the duplicate charge; it will appear in 5 to 10 business days.",
    "technical": "Sorry about that. Please update to the latest version and clear the app cache; that fixes this error.",
    "account": "I've sent a fresh reset link to the address on file. It expires in 60 minutes.",
    "shipping": "I've opened a trace with the courier and will update you within 48 hours.",
    "cancellation": "Your plan is cancelled and won't renew. You keep access until the end of the paid period.",
}


def _page(title: str, sentences: list[str], extra: str = "") -> str:
    body = "".join(f"<p>{s}</p>" for s in sentences)
    return (f"<html><head><title>{title}</title><script>track('pageview')</script></head><body>"
            f"{NAV}{BANNER}<h1>{title}</h1>{body}{extra}{FOOTER}</body></html>")


def _card(rng: random.Random) -> str:
    digits = [4] + [rng.randint(0, 9) for _ in range(14)]
    total = 0
    for i, d in enumerate(reversed(digits)):  # Luhn check digit, so the card validates
        d2 = d * 2 if i % 2 == 0 else d
        total += d2 - 9 if d2 > 9 else d2
    digits.append((10 - total % 10) % 10)
    s = "".join(map(str, digits))
    return " ".join(s[i:i + 4] for i in range(0, 16, 4))


def company_corpus(seed: int = 0, n_tickets: int = 240, near_dup_pages: int = 4, junk: int = 12) -> list[RawRecord]:
    rng = random.Random(seed)
    records: list[RawRecord] = []
    # help centre
    for slug, (title, groups, sentences) in TOPICS.items():
        records.append(RawRecord(f"help/{slug}", "help", _page(title, sentences),
                                 {"title": title, "groups": groups, "public": groups == ["public"],
                                  "updated_at": f"2026-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}"},
                                 {"junk": False, "near_dup_of": None}))
    for i, slug in enumerate(rng.sample(sorted(TOPICS), near_dup_pages)):  # the same article under a legacy URL
        title, groups, sentences = TOPICS[slug]
        edited = list(sentences)
        edited[i % len(edited)] = edited[i % len(edited)].replace(" the ", " this ", 1)
        records.append(RawRecord(f"help/legacy/{slug}", "help", _page(title + " (legacy)", edited),
                                 {"title": title, "groups": groups, "public": groups == ["public"], "updated_at": "2024-03-01"},
                                 {"junk": False, "near_dup_of": f"help/{slug}"}))
    records.append(RawRecord("help/coming-soon", "help", _page("Coming soon", ["This article is coming soon."]),
                             {"title": "Coming soon", "groups": ["public"], "public": True}, {"junk": True}))
    records.append(RawRecord("help/index", "help", _page("Help Centre", []),
                             {"title": "Help Centre", "groups": ["public"], "public": True}, {"junk": True}))
    # tickets: 60 customers, some write many tickets (the leakage trap for random splits)
    customers = [f"C-{1000 + i}" for i in range(60)]
    weights = [1 / (i + 1) for i in range(len(customers))]  # a few heavy users, a long tail
    for i, (text, label) in enumerate(support_tickets(n_tickets, seed=seed + 1)):
        cust = rng.choices(customers, weights=weights)[0]
        name = NAMES[int(cust[2:]) % len(NAMES)]
        first = name.split()[0].lower()
        pii: list[str] = []
        body = text
        if rng.random() < 0.5:
            body += f" You can reach me at {first}.{cust[2:]}@example.com."
            pii.append("EMAIL")
        if rng.random() < 0.3:
            body += f" My number is +44 20 7946 {rng.randint(1000, 9999)}."
            pii.append("PHONE")
        if label == "billing" and rng.random() < 0.3:
            body += f" The card was {_card(rng)}."
            pii.append("CARD")
        records.append(RawRecord(f"tickets/T-{2000 + i}", "tickets", f"From: {name}\n{body}\n\nAgent: {REPLIES[label]}",
                                 {"customer_id": cust, "label": label, "groups": ["support"], "public": False,
                                  "created_at": f"2026-{1 + i * 11 // n_tickets:02d}-{1 + i % 28:02d}"},
                                 {"junk": False, "pii": pii, "name": name}))
    # junk
    for j in range(junk):
        kind = j % 3
        if kind == 0:
            raw = "\n".join(f"2026-05-0{1 + k % 9} 12:0{k % 10}:00 INFO worker-{k % 4} heartbeat ok" for k in range(40))
        elif kind == 1:
            raw = "Ã¢â‚¬â„¢ Ã© ï¿½ï¿½ " * 30 + "\x00\x01"
        else:
            raw = "TODO TODO TODO lorem ipsum " * 6
        records.append(RawRecord(f"junk/{j}", "junk", raw, {"groups": ["eng"], "public": False}, {"junk": True}))
    return records


# ---- support chats (Part 11) -----------------------------------------------------------------------------
FIRST = ["Priya", "Tom", "Ana", "Kenji", "Fatima", "Liam", "Mei", "Oluwaseun", "Sofia", "Daniel", "Aisha", "Lucas",
         "Hana", "Mateo", "Zara", "Noah"]
LAST = ["Natarajan", "Becker", "Souza", "Watanabe", "Zahra", "O'Connor", "Chen", "Adeyemi", "Rossi", "Kim", "Khan",
        "Silva", "Novak", "Garcia", "Ahmed", "Larsen"]
AGENTS = ["Maya Lindqvist", "Arjun Mehta", "Chloe Dubois", "Sam Okafor", "Elena Petrova", "Jonas Weber"]
REPLY_VARIANTS = {
    "billing": [REPLIES["billing"],
                "I can see the second charge. I've reversed it, and the money should be back within 5 to 10 business days.",
                "Sorry for the trouble with your bill. I've corrected the invoice and emailed you an updated receipt."],
    "technical": [REPLIES["technical"],
                  "That error comes from an outdated cache. Sign out, clear the cache in Settings, then sign back in.",
                  "Thanks for the details. Our engineers fixed this in version 4.2, so updating the app should solve it."],
    "account": [REPLIES["account"],
                "I've unlocked your account. You can sign in now; we recommend turning on two-factor authentication.",
                "I've updated the details on your profile. The change can take a few minutes to show everywhere."],
    "shipping": [REPLIES["shipping"],
                 "Your parcel was delayed at the depot and is out for delivery today. Tracking will update by evening.",
                 "I'm sorry it arrived damaged. I've arranged a free replacement, which ships within 24 hours."],
    "cancellation": [REPLIES["cancellation"],
                     "Done: your subscription is cancelled. You'll get a confirmation email in a few minutes.",
                     "I've stopped the renewal. If you change your mind, you can restart the plan from Settings."],
}
FOLLOW_UPS = [("Thanks, that worked.", "Glad to hear it. Have a great day!"),
              ("It still isn't working.", "Sorry about that. I've escalated it to our second-line team, who will email you."),
              ("How long will that take?", "Usually less than two business days. I'll keep the ticket open until it's done.")]


def chat_logs(seed: int = 0, n: int = 400, n_customers: int = 80) -> list[RawRecord]:
    """Support chats as RawRecords whose ``raw`` is a JSON list of {role, content} messages.

    Ground truth in ``truth``: the customer's real name, email, phone and card if mentioned, the agent's name, whether
    an API key leaked into the transcript, and whether the agent's answer was wrong (``bad``)."""
    import json

    rng = random.Random(seed)
    customers = [f"C-{3000 + i}" for i in range(n_customers)]
    names = {c: f"{FIRST[i % len(FIRST)]} {LAST[(i * 7 + 3) % len(LAST)]}" for i, c in enumerate(customers)}
    weights = [1 / (i + 1) ** 0.8 for i in range(n_customers)]
    out: list[RawRecord] = []
    for i, (text, label) in enumerate(support_tickets(n, seed=seed + 7)):
        cust = rng.choices(customers, weights=weights)[0]
        name = names[cust]
        first = name.split()[0]
        agent = rng.choice(AGENTS)
        truth: dict[str, Any] = {"name": name, "agent": agent, "pii": [], "secret": False}
        user = text
        if rng.random() < 0.5:
            email = f"{first.lower()}.{cust[2:]}@example.com"
            user += f" My email is {email}."
            truth["pii"].append("EMAIL")
            truth["email"] = email
        if rng.random() < 0.3:
            phone = f"+44 20 7946 {rng.randint(1000, 9999)}"
            user += f" Call me on {phone}."
            truth["pii"].append("PHONE")
            truth["phone"] = phone
        if label == "billing" and rng.random() < 0.25:
            card = _card(rng)
            user += f" The card was {card}."
            truth["pii"].append("CARD")
            truth["card"] = card
        if rng.random() < 0.3:
            user = f"Hi, this is {name}. " + user
        bad = rng.random() < 0.15
        reply_label = rng.choice([x for x in REPLY_VARIANTS if x != label]) if bad else label
        reply = rng.choice(REPLY_VARIANTS[reply_label])
        assistant = f"Hi {first}, {reply[0].lower()}{reply[1:]} - {agent.split()[0]}"
        if rng.random() < 0.03:
            key = "sk-live-" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(24))
            assistant += f" (internal note: checked with admin key {key})"
            truth["secret"] = True
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
        if rng.random() < 0.35:
            u2, a2 = rng.choice(FOLLOW_UPS[1:] if bad else FOLLOW_UPS)
            messages += [{"role": "user", "content": u2}, {"role": "assistant", "content": a2}]
        escalated = (bad and rng.random() < 0.5) or rng.random() < 0.04
        csat = rng.choice([1, 2, 2, 3]) if bad else rng.choice([3, 4, 5, 5, 5])
        truth["bad"] = bad
        out.append(RawRecord(f"chats/CH-{5000 + i}", "chats", json.dumps(messages),
                             {"customer_id": cust, "agent": agent, "label": label, "csat": csat, "escalated": escalated,
                              "created_at": f"2026-{1 + i * 11 // n:02d}-{1 + i % 28:02d}"}, truth))
    return out
