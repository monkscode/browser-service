"""A native dialog neither ends the run nor gets another answer than the test's (dialogs.py), with the real Agent.

Not in CI (the file's name): whole browser-use sessions. test_dialogs.py holds what runs everywhere.
"""

import logging

import pytest

from browser_service.agent import registration
from tests.test_agent.live_run import click, find, local_site, run, switch

pytestmark = [pytest.mark.integration, pytest.mark.live]

OUT = "<p id=out>nothing yet</p>"
SHOW = "<script>const show = (t) => { document.getElementById('out').textContent = 'Answer ' + t; note(t); };</script>"
ASK = '<button id=ask onclick="{js}">Ask me</button>'
JS = {
    "alert": "alert('Hello'); show('told')",
    "confirm": "show(confirm('Sure?'))",
    "prompt": "show(prompt('Name?', 'Nobody'))",
    "two": "const n = prompt('Name?'); alert('Hi ' + n); show(n)",
    "timer": "setTimeout(() => show(confirm('Sure?')), 700)",
}
PAGES = {f"/{name}": SHOW + ASK.format(js=js) + OUT for name, js in JS.items()} | {
    "/load": SHOW + OUT + "<script>show(confirm('Sure?'))</script>",
    "/frame": "<h1>Outer</h1><iframe id=inner src=/confirm style='margin-left:300px;width:500px;height:200px'></iframe>",
    "/tab": f"<a id=open target=_blank href=/load>Open it</a>{OUT}",
    "/shop": "<a id=open target=_blank href=/confirm>Open it</a>",
    "/leave": "<input id=name placeholder='Your name'><script>addEventListener('beforeunload', (e) => "
    "{ note('asked'); e.preventDefault(); });</script>",
    "/next": "<p id=out>Answer next page</p>",
}
ACCEPT, DISMISS = {"action": "accept"}, {"action": "dismiss"}
ASKED = find("elem_1", "button", expected_text="Ask me")


@pytest.fixture(autouse=True)
def quiet(monkeypatch, caplog):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    caplog.set_level(logging.INFO)


@pytest.fixture
def site():
    with local_site(PAGES) as state:
        yield state


def plan(rule=None, action="click"):
    mark = {"dialog": rule} if rule else {}
    return [
        {"id": "elem_1", "action": action, **mark},
        {"id": "elem_2", "action": "get_text", **mark},
    ]


def answered(caplog):
    return [r.getMessage() for r in caplog.records if "dialog-answered" in r.getMessage()]


@pytest.mark.parametrize(
    "page, rule, answer",
    [
        ("alert", None, "told"),
        ("confirm", None, "true"),  # an older NLRF, or a plan that says nothing: as before
        ("confirm", ACCEPT, "true"),
        ("confirm", DISMISS, "false"),
        ("prompt", None, "null"),
        ("prompt", {"action": "accept", "text": "Ann Lee"}, "Ann Lee"),
        ("prompt", DISMISS, "null"),
        ("two", {"action": "accept", "text": "Ann"}, "Ann"),
        ("timer", DISMISS, "false"),
        ("timer", ACCEPT, "true"),
    ],
)
def test_our_click_opens_it(site, caplog, page, rule, answer):
    found, _ = run(
        f"{site.url}/{page}",
        plan(rule),
        [
            ASKED,
            {"wait": {"seconds": 4 if page == "timer" else 1}},
            find("elem_2", candidate_locator="id=out", expected_text=f"Answer {answer}"),
        ],
    )
    assert site.notes == [answer]
    assert found["elem_1"]["found"] and found["elem_2"]["found"], found["elem_2"].get("error")
    assert len(answered(caplog)) == (2 if page == "two" else 1)  # each one answered once
    told = None if rule else ["prompt" if page == "prompt" else page]
    assert found["elem_1"].get("dialogs") == told and "dialogs" not in found["elem_2"]


def test_playwrights_own_click_opens_it(site, caplog):
    """Without a number the click is Playwright's, and it waits for the dialog to be answered."""
    turns = [
        find("elem_1", x=20, y=17, candidate_locator="id=ask", expected_text="Ask me"),
        find("elem_2", candidate_locator="id=out", expected_text="Answer false"),
    ]
    found, _ = run(f"{site.url}/confirm", plan(DISMISS), turns)
    assert site.notes == ["false"] and found["elem_2"]["found"]


def test_the_agents_click_opens_it(site, caplog):
    turns = [
        find("elem_1", candidate_locator="id=out", expected_text="nothing yet"),
        click("button"),
        find("elem_2", candidate_locator="id=out", expected_text="Answer false"),
    ]
    found, seen = run(f"{site.url}/confirm", plan(DISMISS, action="get_text"), turns)
    assert site.notes == ["false"] and found["elem_2"]["found"]
    assert "[confirm] Sure?" in seen[2]  # the model is told, as before


def test_the_agents_click_without_an_answer_belongs_to_the_latest_element(site):
    turns = [
        find("elem_1", candidate_locator="id=out", expected_text="nothing yet"),
        click("button"),
        find("elem_2", candidate_locator="id=out", expected_text="Answer true"),
    ]
    found, _ = run(f"{site.url}/confirm", plan(action="get_text"), turns)
    assert found["elem_1"]["dialogs"] == ["confirm"] and "dialogs" not in found["elem_2"]


def test_in_a_frame(site, caplog):
    turns = [
        ASKED,
        find("elem_2", candidate_locator="#inner >>> id=out", expected_text="Answer false"),
    ]
    found, _ = run(f"{site.url}/frame", plan(DISMISS), turns)
    assert site.notes == ["false"] and found["elem_1"]["found"]
    assert "Playwright connection" not in str(found["elem_2"].get("error"))


def test_in_a_second_tab(site, caplog):
    """Also the rest of the first tab is still found after it."""
    turns = [
        find("elem_1", "a", expected_text="Open it"),
        find("elem_2", candidate_locator="id=open", expected_text="Open it"),
    ]
    found, _ = run(f"{site.url}/tab", plan(DISMISS), turns)
    assert site.notes == ["false"]
    assert "Playwright connection" not in str(found["elem_2"].get("error"))


@pytest.mark.parametrize("by_point", [False, True])  # True: Playwright's own click
def test_in_a_tab_opened_later_where_the_finder_works(site, caplog, by_point):
    """Playwright was connected on the first tab; the steps after the first are in the second."""
    asked = {"x": 20, "y": 17, "candidate_locator": "id=ask"} if by_point else {"pattern": "button"}
    turns = [
        find("elem_1", "a", expected_text="Open it"),
        switch(1),
        find("elem_2", expected_text="Ask me", **asked),
        find("elem_3", candidate_locator="id=out", expected_text="Answer false"),
    ]
    elements = [
        {"id": f"elem_{at}", "action": action, "dialog": DISMISS}
        for at, action in enumerate(("click", "click", "get_text"), start=1)
    ]
    found, seen = run(f"{site.url}/shop", elements, turns)
    assert site.notes == ["false"] and len(answered(caplog)) == 1
    assert "[confirm] Sure?" in "".join(seen)  # the model is told
    assert "Stale Playwright connection" not in caplog.text
    told = [(found[e["id"]].get("tab"), found[e["id"]].get("tab_opened_by")) for e in elements]
    assert told == [(1, None), (2, "elem_1"), (2, "elem_1")]


def test_while_the_page_loads(site, caplog):
    """Before Playwright is there; no step was reached, so no rule of the plan holds yet."""
    turns = [find("elem_1", candidate_locator="id=out", expected_text="Answer true")]
    found, _ = run(f"{site.url}/load", plan(DISMISS, action="get_text")[:1], turns)
    assert site.notes == ["true"] and found["elem_1"]["found"]
    assert "dialogs" not in found["elem_1"]  # the plan does say what to answer


def test_a_dialog_before_our_listener_is_there(site, caplog, monkeypatch):
    """It falls into the moment Playwright connects and kills Playwright's process; the browser lives, so we connect again."""
    listeners = [lambda *args: None, registration.answer_playwright]
    monkeypatch.setattr(
        registration,
        "answer_playwright",
        lambda *args: (listeners.pop(0) if len(listeners) > 1 else listeners[0])(*args),
    )
    turns = [ASKED, find("elem_2", candidate_locator="id=out", expected_text="Answer false")]
    found, _ = run(f"{site.url}/confirm", plan(DISMISS), turns)
    assert "Stale Playwright connection" in caplog.text
    assert found["elem_2"]["found"], found["elem_2"].get("error")


def test_leaving_the_page(site, caplog):
    turns = [
        find("elem_1", "input", expected_text="Your name"),
        {"navigate": {"url": f"{site.url}/next", "new_tab": False}},
        find("elem_2", candidate_locator="id=out", expected_text="Answer next page"),
    ]
    elements = plan(action="input")
    elements[0]["value"] = "Ann"
    found, _ = run(f"{site.url}/leave", elements, turns)
    assert "asked" in site.notes
    assert found["elem_2"]["found"], found["elem_2"].get("error")


def test_no_secret_in_the_log(site, caplog):
    turns = [ASKED, find("elem_2", candidate_locator="id=out", expected_text="Answer true")]
    found, seen = run(f"{site.url}/confirm", plan(), turns, secrets={"PW": "Sure?"})
    assert found["elem_2"]["found"]
    (line,) = answered(caplog)
    assert "Sure" not in line and "[confirm] Sure?" not in seen[1]
