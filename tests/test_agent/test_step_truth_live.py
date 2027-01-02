"""A typed or clicked step is done only when the element shows it. Real browser and browser-use Agent, scripted model.

The form tells what it would send. On 1.0.89 each refused typing and the click on the list were told as done: an empty
date, "Defekt", "Please choose", "5" went out.

    pytest tests/test_agent/test_step_truth_live.py -m fixture
"""

import logging
import re

import pytest

from browser_service.agent.registration import _do_interaction, _fill_field
from browser_service.agent.step_truth import holds, iso_date, named_option, not_chosen, not_taken
from tests.test_agent.live_run import find, local_site, number, run
from tests.test_agent.page_service import Service, open_page

SENT = (
    "event.preventDefault(); note('sent|' + [...this.querySelectorAll('input, select, .dd-face')]"
    ".map((e) => e.value ?? e.textContent).join('|'))"
)
DD = """<style>.dd{position:relative;width:240px}.dd-face{border:1px solid;padding:6px}.dd-list{display:none;
position:absolute;left:0;right:0;background:#fff;z-index:60;margin:0;padding:0}.dd.open .dd-list{display:block}
.dd-list li{padding:6px;cursor:pointer}</style><script>document.addEventListener('click', (ev) => {
const f = ev.target.closest('.dd-face'), li = ev.target.closest('.dd-list li');
document.querySelectorAll('.dd.open').forEach((x) => { if (!f || x !== f.parentNode) x.classList.remove('open'); });
if (f) f.parentNode.classList.toggle('open');
if (li) { const b = li.closest('.dd'); b.querySelector('.dd-face').textContent = li.textContent;
b.classList.remove('open'); } });</script>"""
TIME = (
    "<div class=dd><div class=dd-face id=tod tabindex=0>Please choose</div><ul class=dd-list>"
    + "".join(f"<li>{t}</li>" for t in ("09:00", "11:00", "13:00", "14:00", "At 11:00"))
    + "</ul></div>"
)
FIELDS = {
    "date": "<input id=f type=date>",
    "kept": "<input id=f type=date value=2027-03-10>",
    "time": "<input id=f type=time>",
    "number": "<input id=f type=number value=1>",
    "text": "<input id=f>",
    "list": "<select id=f><option>Defekt<option>Gefällt nicht</select>",
    "stars": "<select id=f><option>5<option>4<option>3</select>",
    "priced": "<select id=f><option>Please choose<option>Fountain pen (24,90&nbsp;€)"
    "<option>Marker set, 4 colours (6,40&nbsp;€)<option>Marker set, 8 colours (9,40&nbsp;€)</select>",
    "further": "<select id=f><option>Clothes<option>&nbsp;&nbsp;Shoes</select>",
    "towns": "<select id=f><option>Please choose<option>West New York<option>New York (old)</select>",
    "jump": "<select id=f onchange=\"location = '/jump'\"><option>Go to<option>Invoices</select>",
    "tags": "<select id=f onchange='this.selectedIndex = 0'><option>Add a tag<option>Blue pen</select>",
    "blank": "<select id=f onchange='this.selectedIndex = 0'><option><option>Blue pen</select>",
    "dropdown": TIME.replace("id=tod", "id=f"),
    "editors": "<select id=f><option>Please choose<option>editor<option>text editor</select>",
    "only": "<select id=f><option>Please choose<option>text editor</select>",
    "keys": "<select id=f><option>Please choose<option value=b>Key Sesame-4711</select>",
}
PAGES = {
    f"/{name}": f'{DD}<form onsubmit="{SENT}">{html}<button id=save style="margin-top:160px">Save</button></form>'
    for name, html in FIELDS.items()
}


@pytest.fixture
def site():
    with local_site(PAGES) as state:
        yield state


SAVE = find("elem_2", "button id=save", candidate_locator="id=save", expected_text="Save")


def _run(site, page, action, value="", description="the field", turns=(), secrets=None):
    plan = [
        {"id": "elem_1", "action": action, "value": value, "description": description},
        {"id": "elem_2", "action": "click"},
        {"id": "elem_3", "action": "get_text"},
    ]
    step = find("elem_1", r"\w+ id=f\b", candidate_locator="id=f")
    last = find("elem_3", candidate_locator="id=save", expected_text="Save")
    found, seen = run(f"{site.url}/{page}", plan, [step, *turns, SAVE, last], secrets)
    lines = re.findall(r"^.*(elem_1 (?:✅|⚠️).*)$", "\n".join(seen), re.M)
    told = next(
        line for line in lines if "name='q'" not in line and "<locator>" not in line
    )  # no prompt text
    return found["elem_1"], told, site.notes


@pytest.mark.parametrize(
    "page, value, sent, more",
    [
        ("date", "4 January 2027", "2027-01-04", {"typed_value": "2027-01-04"}),
        ("date", "2027-01-04", "2027-01-04", {}),
        ("text", "4 January 2027", "4 January 2027", {}),
        ("list", "Gefällt nicht", "Gefällt nicht", {"chosen": "Gefällt nicht"}),
        ("dropdown", "11:00", "11:00", {"chosen": "11:00"}),
        (
            "priced",
            "Marker set, 4 colours",
            "Marker set, 4 colours (6,40\u00a0€)",
            {"chosen": "Marker set, 4 colours (6,40\u00a0€)"},  # the test picks by the exact label
        ),
        ("further", "Shoes", "\u00a0\u00a0Shoes", {"chosen": "\u00a0\u00a0Shoes"}),
        # a list the page draws itself is picked by the request's words, a space of it is a plain one
        ("dropdown", "At\u00a011:00", "At 11:00", {"chosen": "At 11:00"}),
        # "text" is the value's own word here, no strategy of Select Options By
        ("editors", "text editor", "text editor", {"chosen": "text editor"}),
        ("only", "text editor", "text editor", {"chosen": "text editor"}),
        # the page answers the choice: the list shows its first option again
        ("jump", "Invoices", "Go to", {"chosen": "Invoices"}),
        ("tags", "Blue pen", "Add a tag", {"chosen": "Blue pen"}),
        ("blank", "Blue pen", "", {"chosen": "Blue pen"}),
    ],
)
@pytest.mark.integration
@pytest.mark.fixture
def test_a_typing_step_that_a_form_of_it_can_do_is_done(site, page, value, sent, more):
    result, told, notes = _run(site, page, "input", value)
    assert "performed" in told and "NOT performed" not in told, told
    assert notes == [f"sent|{sent}"]
    assert {key: result[key] for key in ("typed_value", "chosen") if key in result} == more


@pytest.mark.integration
@pytest.mark.fixture
def test_a_chosen_option_that_shows_a_secret_is_not_told(site):
    result, *_ = _run(site, "keys", "input", "b", secrets={"PW": "Sesame-4711"})
    assert result["interaction_status"] == "auto_ok" and "chosen" not in result


@pytest.mark.parametrize(
    "page, value, why",
    [
        ("date", "18 mars 2027", "it takes YYYY-MM-DD"),
        ("kept", "04/01/2027", "it takes YYYY-MM-DD"),
        ("time", "9 am", "it takes HH:MM"),
        ("number", "abc", "it takes digits only"),
        ("list", "Kaputt", "it offers: Defekt, Gefällt nicht"),
        ("towns", "New York", "it offers: Please choose, West New York, New York (old)"),
        ("dropdown", "12:30", "does not show the text"),
    ],
)
@pytest.mark.integration
@pytest.mark.fixture
def test_a_refused_typing_is_told_with_the_reason(site, page, value, why):
    result, told, _ = _run(site, page, "input", value)
    assert "NOT performed" in told and why in told, told
    assert (result["found"], result["interaction_status"]) == (True, "auto_failed")


@pytest.mark.parametrize("action", ["input", "click"])
@pytest.mark.integration
@pytest.mark.fixture
def test_a_secret_among_the_options_is_in_no_reason(site, caplog, action):
    caplog.set_level(logging.INFO)
    _, told, _ = _run(site, "keys", action, "no such", secrets={"PW": "Sesame-4711"})
    assert "NOT performed" in told and "Sesame" not in told
    assert not [r for r in caplog.messages if "step-not-performed" in r and "Sesame" in r]


@pytest.mark.parametrize(
    "kind, text, refused",
    [
        ("date", "4 January 2027", True),
        ("date", "2027-01-04", False),
        ("date", "2027-02-31", True),
        ("time", "9 am", True),
        ("time", "09:00", False),
        ("month", "May 2027", True),
        ("week", "2027-W05", False),
        ("color", "#FFAA00", False),
        ("color", "red", True),
        ("range", "50", False),
        ("range", "500", True),
        ("number", "abc", True),
        ("number", " 12.5 ", False),
        ("text", "4 January 2027", False),
    ],
)
@pytest.mark.integration
@pytest.mark.fixture
async def test_a_text_the_field_does_not_take_is_not_typed(kind, text, refused):
    """Playwright 1.66 raises no error for it and leaves the field empty; what stood there must stay."""
    old = {"date": "2026-05-05", "time": "08:15", "month": "2026-05", "week": "2026-W10"}
    old |= {"color": "#112233", "range": "7", "number": "7", "text": "old"}
    html = f"<label id=l><b id=b>F</b> <input id=f type={kind} value='{old[kind]}'></label>"
    for address in ("id=f", "id=l", "id=b"):
        async with open_page(html) as page:
            note = await _fill_field(page, address, None, text, "elem_1", set())
            assert (note is None) == refused, note
            shown = await page.locator("#f").input_value()
            assert (shown == old[kind]) == refused


@pytest.mark.integration
@pytest.mark.fixture
def test_a_click_on_a_list_chooses_nothing_unless_it_shows_the_option_already(site):
    _, told, _ = _run(site, "stars", "click", description="4 stars radio button in the form")
    assert "click NOT performed: a click on a list chooses nothing, choose '4'" in told
    _, told, _ = _run(site, "stars", "click", description="5 stars radio button in the form")
    assert "click performed" in told
    _, told, _ = _run(site, "stars", "click", description="the rating list")
    assert "it offers: 5, 4, 3" in told


@pytest.mark.integration
@pytest.mark.fixture
def test_the_models_own_date_in_words_reaches_the_date_field(site):
    def own(text):
        return {"input": {"index": int(number("input id=f")(text)), "text": "18 March 2027"}}

    *_, notes = _run(site, "date", "input", "18 mars 2027", turns=[own])
    assert notes == ["sent|2027-03-18"]


@pytest.mark.integration
@pytest.mark.fixture
async def test_a_button_under_an_open_list_is_pressed_and_the_list_stays_as_it_was():
    html = f"{DD}{TIME}<button id=save onclick=\"heard = 'saved'\">Save</button><script>heard = ''</script>"
    async with open_page(html) as page:
        await page.locator("#tod").click()
        done: set = set()
        answer = await _do_interaction(
            None, page, "id=save", "elem_2", None, {"elem_2": {"action": "click"}}, done
        )
        assert (answer[1], done) == ("auto_ok", {"elem_2"})
        assert await page.evaluate("heard") == "saved"
        assert await page.locator("#tod").inner_text() == "Please choose"


@pytest.mark.integration
@pytest.mark.fixture
async def test_a_button_picked_for_a_typing_step_is_not_clicked():
    html = '<button id=f onclick="heard.push(1)">Delete</button><script>heard = []</script>'
    async with open_page(html) as page:
        done: set = set()
        specs = {"elem_1": {"action": "input", "value": "new"}}
        note, status, _, _ = await _do_interaction(None, page, "id=f", "elem_1", None, specs, done)
        assert (status, done) == ("auto_failed", set())
        assert "takes no text" in note and await page.evaluate("heard") == []


@pytest.mark.integration
@pytest.mark.fixture
async def test_a_cell_that_opens_a_field_on_a_click_is_still_typed_into(caplog):
    """No text goes into the cell itself and it is no dropdown: the typing behind the choice still gets its turn."""
    html = "<table><tr><td id=c onclick=\"if (!this.firstElementChild) this.innerHTML = '<input id=i>'\">old</td></table>"
    caplog.set_level(logging.INFO)
    step = {"id": "elem_1", "action": "input", "value": "new", "description": "the cell"}
    async with open_page(html) as page:
        service = Service(page, [step, {**step, "id": "elem_2"}], index={1: "#c"})
        result = await service.call("#c", element_index=1, expected_text="old")
        assert await page.locator("#i").input_value() == "new", caplog.text
        assert "input performed" in result.long_term_memory


def test_only_a_date_in_english_words_is_converted():
    for said in ("4 January 2027", "4 Jan 2027", "January 4, 2027", "Jan 4th, 2027"):
        assert iso_date(said) == "2027-01-04", said
    for said in (
        "18 mars 2027",
        "04/01/2027",
        "4.1.2027",
        "tomorrow",
        "2027-01-04",
        "",
        "31 February 2027",
    ):
        assert iso_date(said) == "", said


def _state(shown, **more):
    return {
        "field": True,
        "list": False,
        "type": "",
        "typable": True,
        "labels": [],
        "shown": shown,
        **more,
    }


def test_what_counts_as_taken():
    assert not not_taken(_state(""), _state("(555) 123"), "555123")  # a mask
    assert not not_taken(_state("5"), _state("5"), "5")  # it was there already
    assert not not_taken(_state(""), None, "x")  # not readable
    assert not_taken(_state("5"), _state("5"), "6")
    assert not_taken(_state("5"), _state(""), "6")
    assert not_taken(_state("", type="date"), _state("", type="date"), "18 mars 2027")
    text = {"field": False}
    assert not_taken(_state("Please choose", **text), _state("14:00", **text), "11:00")
    assert not not_taken(_state("Please choose", **text), _state("at 11:00", **text), "11:00")


def test_the_option_a_click_step_names():
    stars = _state("5", list=True, labels=["5", "4", "3"])
    assert named_option(stars, "4 stars radio button") == "4"
    assert not_chosen(_state("x"), "4 stars") == ""
    assert not not_chosen(stars, "5 stars") and not_chosen(stars, "14 stars")
    assert holds(_state("2027-01-04", type="date"), "4 January 2027")
