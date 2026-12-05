"""Browser and computer-use agents, offline (lesson 57).

A browser agent is the same loop as lesson 3 with a different observation and action space:

    observe the page -> model picks an action (click, type, navigate) -> execute -> observe again

The engineering is in three places, and each is a function here:

1. **The observation.** A raw page is 50-500 KB of HTML: far too big and mostly noise. Agents use
   either a SCREENSHOT (pixels; the model returns x,y coordinates: the "computer use" style) or a
   compact TEXT view of the interactive elements, each with a number ("[7] button 'Add to cart'":
   the accessibility-tree / set-of-marks style). `observe()` builds the text view from HTML.
2. **The action space.** Small, typed, and referring to element NUMBERS from the latest
   observation, not CSS selectors the model invents. `Browser.act()` executes
   click / type / select / navigate / back / done, and every action returns what changed, so the
   model sees the effect of its own action (the main fix for agents that loop).
3. **Safety.** Pages are untrusted input that can contain injected instructions (lesson 22);
   some actions are irreversible (buy, send, delete). `ActionGuard` keeps navigation on an
   allowlist and stops for confirmation before a sensitive click, which is how the
   production computer-use products behave too.

`FakeWeb` is a tiny in-memory website (pages as HTML strings, forms that post to handlers), so
everything runs in tests without a browser. With Playwright, `observe()` would read
`page.content()` (or the accessibility tree) and `act()` would call `page.click()` and friends.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

INTERACTIVE = {"a", "button", "input", "select", "textarea"}
SKIP = {"script", "style", "noscript", "svg", "template"}
VOID = {"input", "br", "img", "hr", "meta", "link", "area", "base", "col", "embed", "source", "track", "wbr"}
SENSITIVE = re.compile(r"\b(buy|purchase|pay|place order|checkout|delete|remove account|transfer|send|submit payment|confirm)\b", re.I)


@dataclass
class Element:
    id: int
    tag: str
    label: str  # visible text, aria-label, placeholder or name: what a human would call it
    attrs: dict[str, str]
    form: int | None = None  # index of the enclosing form

    def describe(self) -> str:
        kind = self.attrs.get("type", self.tag) if self.tag == "input" else self.tag
        if self.tag == "a":
            kind = "link"
        value = f" = {self.attrs['value']!r}" if self.attrs.get("value") and self.tag in ("input", "textarea") else ""
        return f"[{self.id}] {kind} {self.label!r}{value}"


@dataclass
class Page:
    url: str
    title: str
    elements: list[Element]
    text: list[str]  # visible text blocks, in order
    forms: list[dict]  # {"action", "method", "hidden": {name: value}} per form


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[Element] = []
        self.text: list[str] = []
        self.forms: list[dict] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._open: Element | None = None  # a/button/textarea collecting their text
        self._form: int | None = None
        self._hidden_tag: str | None = None  # inside an element hidden from humans (not from naive scrapers)
        self._hidden_depth = 0

    def handle_starttag(self, tag, attrs_list):
        attrs = {k: v or "" for k, v in attrs_list}
        hidden = "hidden" in attrs or "display:none" in attrs.get("style", "").replace(" ", "") or attrs.get("aria-hidden") == "true"
        if tag in SKIP:
            self._skip += 1
        if self._hidden_tag is None and hidden and tag not in VOID:
            self._hidden_tag, self._hidden_depth = tag, 1
        elif self._hidden_tag == tag:
            self._hidden_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "form":
            self.forms.append({"action": attrs.get("action", ""), "method": attrs.get("method", "get").lower(), "hidden": {}})
            self._form = len(self.forms) - 1
        if tag == "input" and attrs.get("type") == "hidden" and self._form is not None and attrs.get("name"):
            self.forms[self._form]["hidden"][attrs["name"]] = attrs.get("value", "")  # submitted, never shown
        if tag in INTERACTIVE and not self._skip and self._hidden_tag is None and attrs.get("type") != "hidden" and not hidden:
            label = attrs.get("aria-label") or attrs.get("placeholder") or attrs.get("name") or attrs.get("value", "")
            el = Element(len(self.elements) + 1, tag, label, attrs, self._form)
            self.elements.append(el)
            if tag in ("a", "button", "textarea", "select"):
                self._open = el

    def handle_endtag(self, tag):
        if tag in SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False
        if tag == "form":
            self._form = None
        if self._open is not None and tag == self._open.tag:
            self._open = None
        if self._hidden_tag == tag:
            self._hidden_depth -= 1
            if self._hidden_depth == 0:
                self._hidden_tag = None

    def handle_data(self, data):
        data = " ".join(data.split())
        if not data or self._skip:
            return
        if self._in_title:
            self.title += data
            return
        if self._hidden_tag is not None:
            return  # humans can't see it; a screenshot agent wouldn't either
        if self._open is not None:
            if self._open.tag != "select" and not self._open.attrs.get("aria-label"):
                self._open.label = f"{self._open.label} {data}".strip()
            return
        self.text.append(data)


def parse(url: str, html: str) -> Page:
    p = _Parser()
    p.feed(html)
    return Page(url, p.title, p.elements, p.text, p.forms)


def observe(page: Page, max_chars: int = 4000) -> str:
    """The text observation sent to the model: title, URL, visible text, then numbered controls.
    Bounded: long pages are cut, keeping every interactive element (that's what the model acts on)."""
    controls = "\n".join(e.describe() for e in page.elements)
    budget = max(0, max_chars - len(controls) - 200)
    text = " ".join(page.text)
    if len(text) > budget:
        text = text[:budget] + " …[page text truncated]"
    return f"URL: {page.url}\nTITLE: {page.title}\nTEXT: {text}\nCONTROLS:\n{controls or '(none)'}"


# ---- a tiny website ---------------------------------------------------------------------------

Handler = Callable[[dict[str, str], dict], str]  # (form fields, server state) -> HTML of the next page


@dataclass
class FakeWeb:
    pages: dict[str, str]  # url -> html
    handlers: dict[str, Handler] = field(default_factory=dict)  # form action url -> handler
    state: dict = field(default_factory=dict)

    def get(self, url: str) -> str:
        if url not in self.pages:
            return "<html><title>404</title><body><p>Not found</p></body></html>"
        return self.pages[url]

    def post(self, url: str, fields: dict[str, str]) -> str:
        if url not in self.handlers:
            return "<html><title>405</title><body><p>No handler</p></body></html>"
        return self.handlers[url](fields, self.state)


# ---- safety -----------------------------------------------------------------------------------


@dataclass
class ActionGuard:
    allowed_hosts: tuple[str, ...]
    confirm: Callable[[str], bool] = lambda description: False  # ask the human; default: refuse

    def check(self, kind: str, target: str, element: Element | None = None) -> str | None:
        """Return a refusal reason, or None to allow."""
        if kind == "navigate":
            host = urlsplit(target).hostname or ""
            if host not in self.allowed_hosts:
                return f"navigation to {host or target!r} is outside the allowed sites {self.allowed_hosts}"
        if kind == "click" and element is not None and SENSITIVE.search(element.label):
            if not self.confirm(f"click {element.label!r} on {target}"):
                return f"{element.label!r} looks irreversible (payment, deletion or sending); the user did not confirm it"
        return None


# ---- the browser --------------------------------------------------------------------------------


@dataclass
class Browser:
    web: FakeWeb
    guard: ActionGuard
    page: Page | None = None
    history: list[str] = field(default_factory=list)
    typed: dict[int, str] = field(default_factory=dict)  # element id -> value typed on this page
    steps: int = 0
    done: str | None = None

    def open(self, url: str) -> str:
        reason = self.guard.check("navigate", url)
        if reason:
            return f"BLOCKED: {reason}"
        if self.page is not None:
            self.history.append(self.page.url)
        self._load(url, self.web.get(url))
        return observe(self.page)  # type: ignore[arg-type]

    def _load(self, url: str, html: str) -> None:
        self.page = parse(url, html)
        self.typed = {}

    def _element(self, eid: int) -> Element:
        assert self.page is not None
        for e in self.page.elements:
            if e.id == eid:
                return e
        raise ValueError(f"no element [{eid}] on this page; use the numbers from the latest observation")

    def act(self, action: dict) -> str:
        """Execute one action and return the new observation (or an error the model can act on).
        action: {"type": "click", "id": 3} | {"type": "type", "id": 2, "text": "..."} |
                {"type": "navigate", "url": "..."} | {"type": "back"} | {"type": "done", "answer": "..."}"""
        self.steps += 1
        kind = action.get("type")
        try:
            if kind == "navigate":
                return self.open(urljoin(self.page.url if self.page else "", action["url"]))
            if kind == "back":
                if not self.history:
                    return "ERROR: no previous page"
                url = self.history.pop()
                self._load(url, self.web.get(url))
                return observe(self.page)  # type: ignore[arg-type]
            if kind == "done":
                self.done = str(action.get("answer", ""))
                return "DONE"
            if self.page is None:
                return "ERROR: open a page first"
            el = self._element(int(action["id"]))
            if kind == "type":
                if el.tag not in ("input", "textarea"):
                    return f"ERROR: [{el.id}] is a {el.tag}, not a text field"
                self.typed[el.id] = str(action["text"])
                return f"Typed into [{el.id}] {el.label!r}.\n" + observe(self.page)
            if kind == "click":
                reason = self.guard.check("click", self.page.url, el)
                if reason:
                    return f"BLOCKED: {reason}"
                if el.tag == "a":
                    return self.open(urljoin(self.page.url, el.attrs.get("href", "")))
                if el.form is not None and (el.tag == "button" or el.attrs.get("type") == "submit"):
                    return self._submit(el.form)
                return f"Clicked [{el.id}]; nothing changed.\n" + observe(self.page)
            return f"ERROR: unknown action type {kind!r}"
        except KeyError as exc:
            return f"ERROR: the action is missing the field {exc}"
        except ValueError as exc:
            return f"ERROR: {exc}"

    def _submit(self, form: int) -> str:
        assert self.page is not None
        fields = dict(self.page.forms[form]["hidden"])
        for e in self.page.elements:
            if e.form == form and e.tag in ("input", "textarea", "select") and e.attrs.get("name"):
                fields[e.attrs["name"]] = self.typed.get(e.id, e.attrs.get("value", ""))
        action = urljoin(self.page.url, self.page.forms[form]["action"])
        self.history.append(self.page.url)
        self._load(action, self.web.post(action, fields))
        return observe(self.page)


def run_episode(policy: Callable[[str, str], dict], browser: Browser, goal: str, start: str, max_steps: int = 15) -> tuple[str | None, list[tuple[dict, str]]]:
    """The agent loop: policy(goal, observation) -> action. Returns (answer, trajectory).
    In production the policy is a model call with the browser actions as tools."""
    obs = browser.open(start)
    trajectory: list[tuple[dict, str]] = []
    for _ in range(max_steps):
        action = policy(goal, obs)
        obs = browser.act(action)
        trajectory.append((action, obs))
        if browser.done is not None:
            break
    return browser.done, trajectory
