"""A deterministic stand-in for a company's messy internal data (Parts 10 and 13).

Real company data is private, so the lessons need something with the same problems, generated reproducibly:

    help centre   HTML pages with navigation, cookie banners and footers repeated on every page; some pages
                  copied to a second URL with small edits (near-duplicates); a few empty or nav-only pages
    tickets       customer tickets (from datasets.support_tickets) with names, emails, phone numbers and card
                  numbers mixed in, an agent's reply, a customer id and a date; some customers write many tickets
    junk          log dumps, encoding garbage and placeholder pages that a quality filter should drop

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
