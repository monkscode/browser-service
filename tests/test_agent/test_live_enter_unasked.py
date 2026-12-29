"""An Enter the request never asked for, with the real Agent (own_step.OwnSteps.send): what we do, what the model is told.

Not in CI (the file's name): whole browser-use sessions. test_enter_unasked.py holds what runs everywhere.
"""

import logging

import pytest

from tests.test_agent.live_run import click, find, local_site, run, switch

pytestmark = [pytest.mark.integration, pytest.mark.live]

OLD = "<ul id=list><li class=item>Blue shirt</li><li class=item>Red cap</li></ul>"
NEW = "<ul id=list><li class=item>Green dress</li><li class=item>Long dress</li></ul>"
SHOP = "<main><div><input id=q name=q><button id=go type=button {js}>Search</button></div>" + OLD
FILTER = """<script>q.oninput = () => { for (const e of document.querySelectorAll('li'))
    e.hidden = !e.textContent.includes(q.value); }</script>"""
KEYS = "<script>onkeydown = (e) => note(e.key); onclick = (e) => note('click ' + e.target.id);</script>"
LOGIN = """<form action=/checked><input id=user name=user><input id=pass name=pass type=password>
<button id=in>Login</button></form>"""
PAGES = {
    "/shop": SHOP.format(js="onclick=\"location = '/results?q=' + q.value\"") + KEYS,
    "/results": NEW + KEYS,
    "/tab": SHOP.format(js="onclick=\"window.open('/results')\""),
    "/dead": SHOP.format(js=""),
    "/form-dead": SHOP.format(js="").replace(
        "<input id=q name=q>",
        "<input id=q onkeydown=\"if (event.key === 'Enter') location = '/results'\">",
    ),
    "/filter": f"<main><input id=q>{OLD.replace('Blue shirt', 'Blue dress')}</main>{FILTER}{KEYS}",
    "/login": LOGIN + KEYS,
    "/add": """<div class=example><button onclick="add()">Add Element</button><div id=more></div><p id=n></p></div>
<script>const add = () => { more.append(Object.assign(document.createElement('button'), {textContent: 'Delete'}));
n.textContent = more.children.length + ' more'; }</script>""",
    "/checked": "<p id=flash>Your username is invalid!</p>",
}
TYPED = {
    "id": "elem_1",
    "action": "input",
    "value": "dress",
    "then": ["press Enter"],
    "enter_unasked": True,
}
READ = {"id": "elem_2", "action": "get_text", "group": True}
FIELD = find("elem_1", "input", candidate_locator="id=q")
ENTER = {"send_keys": {"keys": "Enter"}}
RESULTS = find("elem_2", candidate_locator=".item", expected_text="Green dress", is_collection=True)
OLD_LIST = find("elem_2", candidate_locator=".item", expected_text="Blue shirt", is_collection=True)
NOTHING = {"action": "none", "instead_of": "press Enter"}


@pytest.fixture(autouse=True)
def quiet(monkeypatch, caplog):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    caplog.set_level(logging.INFO)


@pytest.fixture
def site():
    with local_site(PAGES) as state:
        yield state


def test_we_click_the_button_and_the_rest_is_found_behind_it(site):
    found, seen = run(f"{site.url}/shop", [TYPED, READ], [FIELD, RESULTS])
    step = found["elem_1"]["own_step"]
    assert (step["action"], step["best_locator"]) == ("click", "#go")
    assert found["elem_2"]["found"] and site.notes == ["click go"]
    assert "press Enter" not in seen[0] + seen[1]  # the model never hears of it
    assert "the button beside it was clicked · page moved to" in seen[1]
    assert "DONE · next: elem_2" in seen[1]


def test_an_older_caller_gets_the_enter_as_ever(site):
    plan = [{k: v for k, v in TYPED.items() if k != "enter_unasked"}, READ]
    found, seen = run(f"{site.url}/shop", plan, [FIELD, ENTER, OLD_LIST])
    assert "then YOU: press Enter" in seen[0]
    assert "own_step" not in found["elem_1"] and site.notes == ["Enter"]


def test_no_proof_so_the_agent_is_told_to_press_enter(site):
    found, seen = run(f"{site.url}/form-dead", [TYPED, READ], [FIELD, ENTER, RESULTS])
    assert "press Enter" not in seen[0]
    assert "still to do, by you" in seen[1] and "press Enter" in seen[1]
    assert found["elem_2"]["found"] and "own_step" not in found["elem_1"]


def test_a_queued_call_waits_for_the_enter(site):
    """The model saw no Enter in the plan, so it may ask for the next element in the same answer."""
    both = lambda text: [FIELD(text), OLD_LIST(text)]  # noqa: E731
    found, seen = run(f"{site.url}/form-dead", [TYPED, READ], [both, ENTER, RESULTS])
    assert "elem_2: validated" not in seen[1]
    assert found["elem_2"]["found"] and "own_step" not in found["elem_1"]


def test_rows_that_answer_the_typing(site):
    rows = find("elem_2", candidate_locator=".item", expected_text="Blue dress")
    found, seen = run(f"{site.url}/filter", [TYPED, {**READ, "group": False}], [FIELD, rows])
    assert found["elem_1"]["own_step"] == NOTHING and site.notes == []
    assert "DONE · next: elem_2" in seen[1]


def test_the_plan_clicks_the_button(site):
    plan = [
        {"id": "elem_1", "action": "input", "value": "wrong"},
        {**TYPED, "id": "elem_2"},
        {"id": "elem_3", "action": "click", "description": "login button of the form"},
        {"id": "elem_4", "action": "get_text"},
    ]
    turns = [
        find("elem_1", "input id=user", candidate_locator="id=user"),
        find("elem_2", "input id=pass", candidate_locator="id=pass"),
        find("elem_3", "button", candidate_locator="id=in"),
        find("elem_4", candidate_locator="id=flash", expected_text="Your username is invalid!"),
    ]
    found, _ = run(f"{site.url}/login", plan, turns)
    assert found["elem_2"]["own_step"] == NOTHING and "own_step" not in found["elem_3"]
    assert found["elem_4"]["found"] and site.notes == ["click in"]


def test_a_button_that_opens_a_tab(site):
    found, seen = run(f"{site.url}/tab", [TYPED, READ], [FIELD, switch(1), RESULTS])
    assert found["elem_1"]["own_step"]["action"] == "click"
    told = next(line for line in seen[1].splitlines() if line.startswith("elem_1 ✅"))
    assert "a new tab opened" in told
    assert (found["elem_2"].get("tab"), found["elem_2"].get("tab_opened_by")) == (2, "elem_1")


def test_the_plan_ends_with_the_typing(site):
    found, _ = run(f"{site.url}/shop", [TYPED], [FIELD])
    assert found["elem_1"]["own_step"]["action"] == "click"
    found, _ = run(f"{site.url}/dead", [TYPED], [FIELD])
    assert "own_step" not in found["elem_1"]


def test_a_button_that_is_two_after_its_own_click(site):
    """w06: the browser AI clicks it again; the result had left for it long before (click_address.py)."""
    plan = [
        {"id": "elem_1", "action": "click", "then": ["click it again"]},
        {"id": "elem_2", "action": "get_text"},
    ]
    turns = [
        find("elem_1", "button", candidate_locator=".example button"),
        click("button"),
        find("elem_2", candidate_locator="id=n", expected_text="2 more"),
    ]
    found, _ = run(f"{site.url}/add", plan, turns)
    assert found["elem_1"]["best_locator"] == 'role=button[name="Add Element"]'
    assert found["elem_1"]["all_locators"][0]["locator"] == found["elem_1"]["best_locator"]
    assert found["elem_2"]["found"]
