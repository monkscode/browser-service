"""After a step that did not take nothing later is pressed or typed: it is repaired first, else the run only looks.

Real browser and browser-use Agent, scripted model. The page tells on itself: every press and every record that changes is
a note. On 1.0.89 Save went out with the empty date, and the model's own click opened another record.

    pytest tests/test_agent/test_held_steps_live.py -m fixture
"""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from browser_service.agent import step_truth
from browser_service.agent.held_steps import HeldSteps
from browser_service.agent.step_truth import same_value, swapped
from tests.test_agent.live_run import click, find, local_site, number, run

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

DD = """<style>.dd{position:relative;width:240px}.dd-list{display:none;position:absolute;background:#fff;margin:0}
.dd.open .dd-list{display:block}</style><div class=dd><div id=tod tabindex=0 onclick="this.parentNode.classList.toggle('open')">
Please choose</div><ul class=dd-list><li tabindex=0 onclick="tod.textContent = '11:00';
this.closest('.dd').classList.remove('open')">11:00</li><li tabindex=0>13:00</li></ul></div>"""
SEARCH = """<div>City <b id=face>none</b> <input id=city onclick="opts.hidden = false"></div><ul id=opts hidden>
<li tabindex=0 onmousedown="face.textContent = 'Pune (IN)'; opts.hidden = true">Pune (IN)</li></ul>
<button id=save onclick="note('sent|' + face.textContent)">Save</button>"""
FORM = """<form onsubmit="event.preventDefault(); note('sent|' + [...this.elements].filter((e) => e.id !== 'save')
.map((e) => e.type === 'checkbox' ? e.checked : e.value).join('|'))">{fields}<button id=save>Save</button></form>"""
REST = """<a id=carol href="/carol">Carol Dent</a> <a id=del href="/delete">Delete</a>
<button id=mark onclick="note('marked')">Mark as answered</button><textarea id=memo onchange="note('memo')"></textarea>
<p id=out>8 rows</p><div id=host></div><script>host.attachShadow({ mode: 'open' }).innerHTML =
'<button id=deep>Cancel order</button>'; host.shadowRoot.firstChild.onclick = () => note('deep')</script>"""
SINCE = "<label>Since <input id=since type=date></label>"
PAGES = {
    "/date": FORM.format(fields=SINCE) + REST,
    "/mail": FORM.format(fields="<label>Mail <input id=mail></label>") + REST,
    "/box": FORM.format(
        fields='<label><input id=terms type=checkbox onclick="window.n = (window.n || 0) + 1;'
        ' if (n < 2) event.preventDefault()">Terms</label>'
    )
    + REST,
    "/time": DD
    + '<div style="height:60px"></div><button id=save onclick="note(\'sent|\' + tod.textContent)">Save</button>',
    "/city": SEARCH,
    "/stars": FORM.format(fields="<select id=stars><option>5<option>4<option>3</select>") + REST,
    "/pens": FORM.format(
        fields="<select id=pen><option>Please choose<option>Ink<option>Blue pen</select>"
    )
    + REST,
    "/ship": FORM.format(fields="<select id=pen><option>Standard shipping<option>Express</select>")
    + REST,
    "/ink": FORM.format(
        fields="<select id=ink><option>Please choose<option>Ink (6,40&nbsp;€)<option>Pen (2,10&nbsp;€)</select>"
    )
    + REST,
    "/further": FORM.format(
        fields="<select id=ink><option>Please choose<option>&nbsp;&nbsp;Blue<option>&nbsp;&nbsp;Red</select>"
    )
    + REST,
    # filled only when it is opened: our own pick fails, the model's does not
    "/late": FORM.format(
        fields="<select id=ink onclick=\"if (this.options.length < 2) this.insertAdjacentHTML('beforeend', "
        "'<option>Ink (6,40&nbsp;€)<option>&nbsp;&nbsp;Blue')\"><option>Please choose</select>"
    )
    + REST,
    "/all": FORM.format(
        fields="<input id=who><select id=stars><option>5<option>4</select><label><input id=ok type=checkbox>Fine</label>"
    )
    + REST,
    "/two": FORM.format(fields=SINCE + "<label>Until <input id=until type=date></label>") + REST,
    "/price": FORM.format(fields="<input id=price type=number step=any>") + REST,
    "/again": FORM.format(fields=SINCE)
    + REST
    + """<div id=rows><button id=away onclick="note('away')">Remove Carol</button></div><script>
since.addEventListener('change', () => setTimeout(() => rows.innerHTML = rows.innerHTML, 50))</script>""",
    "/away": FORM.format(fields=SINCE)
    + REST
    + """<button id=away type=button onclick="note('away')">Remove Carol</button>""",
    "/code": """<div id=code style="width:300px;height:60px;border:1px solid" onclick="ta.focus()"><textarea id=ta
style="width:2px;height:10px;opacity:0.01"></textarea><pre id=pre>&nbsp;</pre></div><script>let txt = '';
ta.oninput = () => { txt += ta.value; ta.value = ''; pre.textContent = txt; }</script>
<button id=save onclick="note('sent|' + txt)">Save</button>""",
    # pages that take no typed text: the calendar opens by the icon, the list is drawn anew each time it opens
    "/icon": """<table><tr><td><div><input id=day readonly oninput="this.value = ''"><button id=cal
onclick="pop.hidden = false">&#128197;</button></div></td><td><button id=bin onclick="note('bin')">&#128465;</button></td></tr></table>
<button id=all onclick="note('all')">Remove all</button><div id=pop hidden><button id=d18
onclick="day.value = '2027-03-18'; pop.hidden = true">18</button></div>
<button id=save onclick="note('sent|' + day.value)">Save</button>""",
    "/anew": """<div id=tod tabindex=0 role=combobox aria-haspopup=listbox style="width:200px">Please choose</div>
<div id=portal style="height:80px"></div><script>tod.onclick = () => { portal.innerHTML = portal.innerHTML ? '' :
'<ul role=listbox><li role=option tabindex=0 onclick="tod.textContent = this.textContent; portal.innerHTML = String()">11:00</li></ul>'; }
</script><button id=save onclick="note('sent|' + tod.textContent)">Save</button>""",
    "/towns": SEARCH.replace(
        "</ul>",
        "<li id=mum tabindex=0 onmousedown=\"face.textContent = 'Mumbai'; opts.hidden = true\">Mumbai</li></ul>",
    ),
    "/inert": SEARCH.replace("face.textContent = 'Pune (IN)'; opts.hidden = true", ""),
    "/locked": FORM.format(
        fields="<input id=who value=Ann readonly oninput=\"this.value = 'Ann'\">"
    )
    + REST,
    "/clock": FORM.format(fields="<input id=at type=time>") + REST,
    # the choice shows only after the list's own "Apply"; "Clear" empties the field
    "/apply": """<div>Size <input id=size value=Small readonly onclick="pop.hidden = false"></div><div id=pop hidden><ul>
<li id=big tabindex=0 onmousedown="window.v = this.textContent">Large - $5</li>
<li id=huge tabindex=0 onmousedown="window.v = this.textContent">Extra Large - $7</li></ul>
<button id=ok onclick="size.value = window.v; pop.hidden = true">Apply</button>
<button id=none onclick="size.value = ''; pop.hidden = true">Clear</button></div><div style="height:90px"></div>
<button id=save onclick="note('sent|' + size.value)">Save</button>""",
    # the list stays open in the field's own block; "Clear" puts another size back. Two options fit, so our own try fails
    "/reset": """<div>Size <input id=size readonly onclick="pop.hidden = false"><div id=pop hidden><ul>
<li id=big tabindex=0 onmousedown="window.v = this.textContent">Large size - $5</li>
<li id=huge tabindex=0 onmousedown="window.v = this.textContent">Extra Large size - $7</li></ul><div>
<button id=more onclick="this.title = 'x'">Show more</button>
<button id=none onclick="size.value = 'Medium size'">Clear</button>
<button id=ok onclick="size.value = window.v; pop.hidden = true">Apply</button></div></div></div>
<div style="height:60px"></div><button id=save onclick="note('sent|' + size.value)">Save</button>""",
    # never empty: the quantity goes back to its 1
    "/quantity": FORM.format(
        fields='<input id=many type=number value=1 oninput="if (!this.value) this.value = 1">'
    )
    + REST,
    # a calendar that opens in January, whatever the request says
    "/month": """<table><tr><td><div><input id=day readonly oninput="this.value = ''"><button id=cal
onclick="pop.hidden = false">&#128197;</button></div></td></tr></table><div id=pop hidden>
<button id=next onclick="window.m = '03'">Next</button><div><button id=d17>17</button>
<button id=d18 onclick="day.value = '18/' + (window.m || '01') + '/2027'; pop.hidden = true">18</button></div></div>
<button id=save onclick="note('sent|' + day.value)">Save</button>""",
    # the page's own list beside a time field: the test can type there
    "/times": """<div>At <input id=at type=time onfocus="opts.hidden = false"></div><ul id=opts hidden>
<li tabindex=0 onmousedown="at.value = '11:00'; opts.hidden = true">11:00</li><li tabindex=0>13:00</li></ul>
<button id=save onclick="note('sent|' + at.value)">Save</button>""",
    # the choice opens another page, without the list
    "/goes": """<p id=out>8 rows</p><select id=pen onchange="location.href = '/carol'"><option>Please choose
<option>Blue pen<option>Blue ink</select>""",
    "/carol": "<h1>Carol</h1><script>note('carol')</script>",
    "/delete": "<h1>Deleted</h1><script>note('deleted')</script>",
}


@pytest.fixture
def site():
    with local_site(PAGES) as state:
        yield state


def own(name, pattern, **params):
    return lambda text: {name: {"index": int(number(pattern)(text)), **params}}


def step(number_, action, value="", **more):
    return {"id": f"elem_{number_}", "action": action, "value": value, **more}


def at(element_id, css, text=None):
    return find(element_id, rf"\w+ id={css}\b", candidate_locator=f"id={css}", expected_text=text)


DATE = at("elem_1", "since")
SAVE = at("elem_2", "save", "Save")
MARK = at("elem_3", "mark", "Mark as answered")
OUT = find("elem_4", candidate_locator="id=out", expected_text="8 rows")
PLAN = [step(1, "input", "18 mars 2027"), step(2, "click"), step(3, "click"), step(4, "get_text")]
RIGHT = own("input", "input id=since", text="2027-03-18")
# one of each kind the model has; the page hears every one
ACTS = [
    click("a id=carol"),
    click("a id=del"),
    click("button id=mark"),
    click("button id=deep"),
    click("button id=save"),
    own("input", "textarea id=memo", text="hello"),
    {"send_keys": {"keys": "Enter"}},
    {"evaluate": {"code": "note('script')"}},
]


def told(seen, words):
    return [line for line in "\n".join(seen).splitlines() if words in line]


def test_repaired_when_sent_back_then_saved_once_and_all_goes_on(site):
    turns = [DATE, SAVE, RIGHT, SAVE, MARK, OUT]
    found, seen = run(f"{site.url}/date", PLAN, turns)
    assert site.notes == ["sent|2027-03-18", "marked"]
    assert all(r["found"] and "held_steps" not in r for r in found.values())
    assert found["elem_1"]["typed_value"] == "2027-03-18"  # what the finished test types
    line = told(seen, "elem_2 found, click HELD BACK: elem_1 was not done")[0]
    assert "it takes YYYY-MM-DD" in line and "type '18 mars 2027' in the form it takes" in line
    assert "then call find_unique_locator for elem_2 again" in line


def test_repaired_at_the_third_time(site):
    run(f"{site.url}/date", PLAN, [DATE, SAVE, SAVE, SAVE, RIGHT, SAVE, MARK, OUT])
    assert site.notes == ["sent|2027-03-18", "marked"]


def test_never_repaired_nothing_is_pressed_and_the_result_names_the_step(site):
    turns = [DATE, SAVE, SAVE, SAVE, SAVE, *ACTS, MARK, *ACTS[3:], OUT]
    found, seen = run(f"{site.url}/date", PLAN, turns)
    assert site.notes == []
    assert found["elem_1"]["held_steps"] == 2
    assert [r["found"] for r in found.values()] == [True] * 4
    assert told(seen, "click was NOT done: elem_1 was not done before it")


def test_a_repair_may_not_press_anything_else(site):
    """Sent back to the date, the model presses the other things of the page instead."""
    run(f"{site.url}/date", PLAN, [DATE, SAVE, *ACTS, RIGHT, SAVE, MARK, OUT])
    assert site.notes == ["sent|2027-03-18", "marked"]


def test_in_its_own_turn_on_the_failed_step_it_may_not_send_the_form(site):
    enter = {"send_keys": {"keys": "Enter"}}
    run(f"{site.url}/date", PLAN, [DATE, click("button id=save"), enter, RIGHT, SAVE, MARK, OUT])
    assert site.notes == ["sent|2027-03-18", "marked"]


def test_with_no_failed_step_every_step_and_every_own_act_goes_through(site):
    plan = [step(1, "input", "2027-03-18"), *PLAN[1:]]
    found, _ = run(f"{site.url}/date", plan, [DATE, SAVE, *ACTS[2:4], ACTS[5], ACTS[7], MARK, OUT])
    assert set(site.notes) == {"sent|2027-03-18", "marked", "deep", "memo", "script"}
    assert (site.notes.count("sent|2027-03-18"), site.notes.count("marked")) == (1, 2)
    assert all("held_steps" not in r for r in found.values())


def test_a_field_left_empty_on_purpose_holds_nothing(site):
    plan = [step(1, "input", ""), step(2, "click"), step(3, "click"), step(4, "get_text")]
    found, _ = run(f"{site.url}/mail", plan, [at("elem_1", "mail"), SAVE, MARK, OUT])
    assert site.notes == ["sent|", "marked"]
    assert all("held_steps" not in r for r in found.values())


def test_only_reads_after_the_failed_step_are_as_ever(site):
    plan = [PLAN[0], step(2, "get_text"), step(3, "get_text", shows="7 rows")]
    last = find("elem_3", candidate_locator="id=out", expected_text="8 rows")
    found, _ = run(f"{site.url}/date", plan, [DATE, SAVE, last])
    assert found["elem_3"]["shown_text"] == "8 rows"
    assert "held_steps" not in found["elem_1"]


def test_behind_a_held_step_a_read_says_nothing_about_the_page(site):
    plan = [*PLAN[:2], step(3, "get_text", shows="7 rows")]
    last = find("elem_3", candidate_locator="id=out", expected_text="8 rows")
    found, _ = run(f"{site.url}/date", plan, [DATE, SAVE, SAVE, SAVE, SAVE, last])
    assert found["elem_3"]["found"] and "shown_text" not in found["elem_3"]
    assert found["elem_1"]["held_steps"] == 1


def test_not_found_twice_then_the_model_opens_another_record(site):
    """The run of 1 Jan: two failed calls for John Doe's row, then its own click on Carol Dent, no call in between."""
    gone = find("elem_1", candidate_locator="id=nope", expected_text="John Doe")
    plan = [step(1, "click"), *PLAN[1:]]
    found, _ = run(f"{site.url}/date", plan, [gone, gone, *ACTS, gone, SAVE, MARK, *ACTS, OUT])
    assert site.notes == []
    assert (found["elem_1"]["found"], found["elem_1"]["held_steps"]) == (False, 2)
    assert found["elem_3"]["found"]


def test_a_step_that_was_skipped_is_asked_for_first(site):
    plan = [step(1, "input", "2027-03-18"), *PLAN[1:]]
    _, seen = run(f"{site.url}/date", plan, [SAVE, DATE, SAVE, MARK, OUT])
    assert site.notes == ["sent|2027-03-18", "marked"]
    assert told(seen, "Call find_unique_locator for elem_1 now")


def test_a_box_that_needs_a_second_click_is_ticked_by_the_model_then_sent(site):
    plan = [step(1, "check"), *PLAN[1:]]
    turns = [at("elem_1", "terms"), SAVE, click("input id=terms"), SAVE, MARK, OUT]
    found, _ = run(f"{site.url}/box", plan, turns)
    assert site.notes == ["sent|true", "marked"]
    assert "held_steps" not in found["elem_1"]


def test_a_self_made_list_is_repaired_by_opening_it_and_picking(site):
    plan = [step(1, "input", "11 o'clock"), step(2, "click"), step(3, "get_text")]
    last = find("elem_3", candidate_locator="id=save", expected_text="Save")
    face = click("div id=tod")
    # our own try left the list open: the first click closes it, which is no repair
    run(
        f"{site.url}/time",
        plan,
        [at("elem_1", "tod"), SAVE, face, SAVE, face, click("li"), SAVE, last],
    )
    assert site.notes == ["sent|11:00"]


def test_a_choice_that_shows_beside_its_empty_search_field_is_a_repair(site):
    plan = [step(1, "select", "Pune, India"), step(2, "click"), step(3, "get_text")]
    last = find("elem_3", candidate_locator="id=save", expected_text="Save")
    turns = [at("elem_1", "city"), SAVE, click("input id=city"), click("li"), SAVE, last]
    found, _ = run(f"{site.url}/city", plan, turns)
    assert site.notes == ["sent|Pune (IN)"]
    assert found["elem_1"]["option_label"] == "Pune (IN)"  # the finished test picks by it


def test_a_choice_in_the_same_list_does_what_the_click_was_for(site):
    plan = [
        step(1, "click", description="4 stars radio button"),
        step(2, "select", "4"),
        step(3, "click"),
    ]
    turns = [at("elem_1", "stars"), at("elem_2", "stars"), at("elem_3", "save", "Save")]
    found, _ = run(f"{site.url}/stars", plan, turns)
    assert site.notes == ["sent|4"]
    assert "held_steps" not in found["elem_1"]


def test_an_option_the_model_chose_for_a_click_goes_to_the_finished_test(site):
    plan = [step(1, "click", description="4 stars radio button"), *PLAN[1:]]
    turns = [
        at("elem_1", "stars"),
        own("select_dropdown", "select id=stars", text="4"),
        SAVE,
        MARK,
        OUT,
    ]
    found, _ = run(f"{site.url}/stars", plan, turns)
    assert site.notes == ["sent|4", "marked"]
    assert found["elem_1"]["chosen"] == "4"


def test_a_run_in_which_every_step_takes_reads_word_for_word_as_before(site):
    """These are the lines of 1.0.89: run on it, this test passes too."""
    plan = [
        step(1, "input", "Ann"),
        step(2, "select", "4"),
        step(3, "check"),
        step(4, "click"),
        step(5, "get_text", shows="7 rows"),
        step(6, "get_text"),
    ]
    out = [find(f"elem_{n}", candidate_locator="id=out", expected_text="8 rows") for n in (5, 6)]
    turns = [
        at("elem_1", "who"),
        at("elem_2", "stars"),
        at("elem_3", "ok"),
        at("elem_4", "save", "Save"),
        *out,
    ]
    found, seen = run(f"{site.url}/all", plan, [*turns])
    assert site.notes == ["sent|Ann|4|true"]
    lines = re.findall(r"^.*?(elem_\d (?:✅|validated).*= id=.*)$", "\n".join(seen), re.M)
    assert list(dict.fromkeys(lines)) == [
        "elem_1 ✅ input performed · validated = id=who · DONE · next: elem_2",
        "elem_2 ✅ select performed · validated = id=stars · DONE · next: elem_3",
        "elem_3 ✅ check performed · validated = id=ok · box now ticked · DONE · next: elem_4",
        "elem_4 ✅ click performed · validated = id=save · DONE · next: elem_5",
        "elem_5 validated = id=out · DONE · next: elem_6",
    ]
    assert found["elem_5"]["shown_text"] == "8 rows"
    assert not {"held_steps", "typed_value", "chosen"} & {key for r in found.values() for key in r}


# ---- what the review of 1 Jan 2027 found ----


def test_a_repair_in_vain_names_the_right_step(site):
    """The model types the same words again: browser-use says "typed", the field is empty."""
    again = own("input", "input id=since", text="18 mars 2027")
    found, _ = run(f"{site.url}/date", PLAN, [DATE, SAVE, again, SAVE, SAVE, SAVE, MARK, OUT])
    assert site.notes == []
    assert found["elem_1"]["held_steps"] == 2
    assert "held_steps" not in found["elem_2"]


def test_after_a_repair_in_vain_another_page_repairs_nothing(site):
    again = own("input", "input id=since", text="18 mars 2027")
    other = {"navigate": {"url": f"{site.url}/mail", "new_tab": False}}
    run(f"{site.url}/date", PLAN, [DATE, SAVE, again, other, SAVE, MARK, OUT])
    assert site.notes == []


def test_another_day_or_option_than_the_request_says_is_no_repair(site):
    """ "31 February": what the page says to a wrong date is what the test is about. And "4 stars" is not 3."""
    wrong = own("input", "input id=since", text="2027-02-28")
    plan = [step(1, "input", "31 February 2027"), *PLAN[1:]]
    found, _ = run(f"{site.url}/date", plan, [DATE, SAVE, wrong, SAVE, SAVE, SAVE, MARK, OUT])
    assert site.notes == []
    assert found["elem_1"]["held_steps"] == 2 and "typed_value" not in found["elem_1"]
    three = own("select_dropdown", "select id=stars", text="3")
    plan = [step(1, "click", description="4 stars radio button"), *PLAN[1:]]
    stars = at("elem_1", "stars")
    run(f"{site.url}/stars", plan, [stars, three, SAVE, SAVE, SAVE, SAVE, MARK, OUT])
    assert site.notes == []


def test_a_choice_the_list_does_not_offer_is_no_repair(site):
    """browser-use tells no error for it. Another option than the one with the request's word is none either."""

    def chosen(text):
        return own("select_dropdown", "select id=pen", text=text)

    for action in ("input", "select"):
        plan, pen = [step(1, action, "pen"), *PLAN[1:]], at("elem_1", "pen")
        for wrong in ("pen", "Ink"):
            turns = [pen, chosen(wrong), SAVE, SAVE, SAVE, SAVE, MARK, OUT]
            run(f"{site.url}/pens", plan, turns)
            assert site.notes == [], (action, wrong)
        run(
            f"{site.url}/pens",
            plan,
            [pen, chosen("pen"), SAVE, chosen("Blue pen"), SAVE, MARK, OUT],
        )
        assert site.notes == ["sent|Blue pen", "marked"], action
        site.notes.clear()


def test_a_right_choice_made_again_is_a_repair(site):
    """The list showed it from the start: nothing changes when the model chooses it."""
    pen, again = (
        at("elem_1", "pen"),
        own("select_dropdown", "select id=pen", text="Standard shipping"),
    )
    for action, key in (("input", "chosen"), ("select", "option_label")):
        for value in ("Standard", "Normal"):  # the page may use other words
            plan = [step(1, action, value), *PLAN[1:]]
            found, _ = run(f"{site.url}/ship", plan, [pen, again, SAVE, MARK, OUT])
            assert site.notes == ["sent|Standard shipping", "marked"], (action, value)
            assert found["elem_1"][key] == "Standard shipping"
            site.notes.clear()


def test_the_option_the_model_chose_keeps_the_page_s_own_spaces(site):
    """ "(6,40&nbsp;€)": the test picks by the exact label, a plain space finds no such option."""
    pen, right = (
        at("elem_1", "ink"),
        own("select_dropdown", "select id=ink", text="Ink (6,40\u00a0€)"),
    )
    for action, key in (("input", "chosen"), ("select", "option_label")):
        plan = [step(1, action, "Tinte"), *PLAN[1:]]
        found, _ = run(f"{site.url}/ink", plan, [pen, right, SAVE, MARK, OUT])
        assert found["elem_1"][key] == "Ink (6,40\u00a0€)", action


def test_an_option_the_model_chose_further_in_keeps_its_blanks(site):
    blue = at("elem_1", "ink"), own("select_dropdown", "select id=ink", text="\u00a0\u00a0Blue")
    plan = [step(1, "input", "Tinte"), *PLAN[1:]]
    found, _ = run(f"{site.url}/further", plan, [*blue, SAVE, MARK, OUT])
    assert found["elem_1"]["chosen"] == "\u00a0\u00a0Blue"


def test_an_option_that_differs_from_the_plan_in_its_blanks_only_is_told(site):
    for value, label in (("Ink (6,40 €)", "Ink (6,40\u00a0€)"), ("Blue", "\u00a0\u00a0Blue")):
        picked = own("select_dropdown", "select id=ink", text=label)
        plan = [step(1, "select", value), *PLAN[1:]]
        found, _ = run(f"{site.url}/late", plan, [at("elem_1", "ink"), picked, SAVE, MARK, OUT])
        assert found["elem_1"]["option_label"] == label


def test_a_page_that_draws_itself_anew_opens_nothing(site):
    turns = [DATE, SAVE, {"wait": {"seconds": 1}}, click("button id=away"), RIGHT, SAVE, MARK, OUT]
    run(f"{site.url}/again", PLAN, turns)
    assert site.notes == ["sent|2027-03-18", "marked"]


def test_in_its_own_turn_on_the_failed_step_it_opens_no_link(site):
    turns = [DATE, click("a id=del"), RIGHT, SAVE, MARK, OUT]
    run(f"{site.url}/date", PLAN, turns)
    assert site.notes == ["sent|2027-03-18", "marked"]


def test_in_its_own_turn_on_the_failed_step_it_presses_no_script_button(site):
    """A button a script listens to, and a script of the agent's own, change records as a form's button does."""
    by_hand = {"evaluate": {"code": "document.getElementById('away').click()"}}
    turns = [DATE, click("button id=away"), by_hand, RIGHT, SAVE, MARK, OUT]
    run(f"{site.url}/away", PLAN, turns)
    assert site.notes == ["sent|2027-03-18", "marked"]


def test_a_repaired_step_is_not_asked_for_again_when_the_next_one_fails(site):
    plan = [step(1, "input", "18 mars 2027"), step(2, "input", "19 mars 2027"), *PLAN[2:]]
    until = at("elem_2", "until")
    wait = {"wait": {"seconds": 1}}
    turns = [DATE, until, RIGHT, until, MARK, MARK, MARK, MARK, OUT, wait, wait]
    found, seen = run(f"{site.url}/two", plan, turns)
    assert site.notes == []
    assert found["elem_2"]["held_steps"] == 1
    assert len(seen) == 9  # the run ends with its last element


def test_a_number_goes_to_the_finished_test_as_the_field_took_it(site):
    plan = [step(1, "input", "1,500"), *PLAN[1:]]
    found, _ = run(f"{site.url}/price", plan, [at("elem_1", "price"), SAVE, MARK, OUT])
    assert site.notes == ["sent|1500", "marked"]
    assert found["elem_1"]["typed_value"] == "1500"


def test_a_code_editor_that_empties_its_field_is_repaired_by_typing(site):
    plan = [step(1, "input", "hello"), step(2, "click"), step(3, "get_text")]
    last = find("elem_3", candidate_locator="id=save", expected_text="Save")
    turns = [
        at("elem_1", "code"),
        SAVE,
        lambda text: {
            "input": {"index": int(number("(?:div id=code|textarea)")(text)), "text": "hello"}
        },
        SAVE,
        last,
    ]
    run(f"{site.url}/code", plan, turns)
    assert len(site.notes) == 1 and "hello" in site.notes[0]


# ---- what the second review of 1 Jan 2027 found ----

READ = find("elem_3", candidate_locator="id=save", expected_text="Save")


def test_typing_in_vain_into_a_locked_field_is_no_repair(site):
    """browser-use says "typed", the locked field of a calendar stays empty. On the first cures Save went out empty."""
    plan = [step(1, "input", "18 mars 2027"), step(2, "click"), step(3, "get_text")]
    again = own("input", "input id=day", text="2027-03-18")
    found, _ = run(f"{site.url}/icon", plan, [at("elem_1", "day"), SAVE, again, *[SAVE] * 3, READ])
    assert site.notes == []
    assert found["elem_1"]["held_steps"] == 1


def test_the_icon_beside_a_locked_field_opens_its_calendar_and_no_other_button_is_pressed(site):
    plan = [step(1, "input", "18 mars 2027"), step(2, "click"), step(3, "get_text")]
    others = [click("button id=bin"), click("button id=all")]
    turns = [at("elem_1", "day"), *others, click("button id=cal"), click("button id=d18")]
    run(f"{site.url}/icon", plan, [*turns, SAVE, READ])
    assert site.notes == ["sent|2027-03-18"]


def pick(text):
    """The option; the list is opened first when the model does not see it."""
    return click("li" if number("li")(text) else "div id=tod")(text)


def test_an_option_our_first_try_left_open_is_picked_after_the_second(site):
    plan = [step(1, "input", "11 o'clock"), step(2, "click"), step(3, "get_text")]
    time_ = at("elem_1", "tod")
    run(f"{site.url}/anew", plan, [time_, time_, pick, pick, SAVE, SAVE, READ])
    assert site.notes[0] == "sent|11:00"


def test_an_option_of_the_list_that_the_step_before_opened_is_picked(site):
    plan = [step(1, "click"), step(2, "input", "11 o'clock"), step(3, "click"), step(4, "get_text")]
    save = at("elem_3", "save", "Save")
    last = find("elem_4", candidate_locator="id=save", expected_text="Save")
    turns = [at("elem_1", "tod"), at("elem_2", "tod"), pick, pick, save, save, last]
    run(f"{site.url}/anew", plan, turns)
    assert site.notes[0] == "sent|11:00"


def test_words_typed_in_the_search_field_of_a_list_choose_nothing(site):
    plan = [step(1, "select", "Pune, India"), step(2, "click"), step(3, "get_text")]
    words = own("input", "input id=city", text="Pune")
    run(f"{site.url}/city", plan, [at("elem_1", "city"), SAVE, words, SAVE, SAVE, SAVE, READ])
    assert site.notes == []


# ---- what CodeRabbit found on pull request 125: a change is no repair, the page must show the request's own value ----


async def test_a_page_the_agent_opens_does_not_make_up_for_a_failed_click():
    """The button is gone and the address is a new one: after our own click it worked late, after the agent's "go to" it
    did not."""
    gone = SimpleNamespace(evaluate=AsyncMock(side_effect=Exception("no such element")))

    async def after(act):
        page = SimpleNamespace(url="/john")
        held = HeldSteps(
            {"elem_1": {"action": "click", "value": ""}},
            set(),
            closed=lambda _: False,
            failed_calls=lambda _: 0,
            hide=str,
            secret=lambda _: None,
        )
        await held.tried("elem_1", "auto_failed", page, gone, None, "", None, page.url)
        if act:
            assert await held.refuses(act, {}, AsyncMock()) == ""
        page.url = "/carol"
        await held.acted(None)
        return await held.is_open("elem_1")

    assert [await after(act) for act in ("", "navigate", "go_back")] == [False, True, True]


def test_another_option_of_a_self_made_list_is_no_repair(site):
    plan = [step(1, "select", "Pune, India"), step(2, "click"), step(3, "get_text")]
    opened, city = click("input id=city"), at("elem_1", "city")
    wrong, right = click("li id=mum"), click("li")
    run(f"{site.url}/towns", plan, [city, SAVE, opened, wrong, SAVE, SAVE, SAVE, READ])
    assert site.notes == []
    run(f"{site.url}/towns", plan, [city, SAVE, opened, wrong, SAVE, opened, right, SAVE, READ])
    assert site.notes == ["sent|Pune (IN)"]


def test_an_option_that_does_nothing_is_no_repair(site):
    plan = [step(1, "select", "Pune, India"), step(2, "click"), step(3, "get_text")]
    turns = [at("elem_1", "city"), SAVE, click("input id=city"), click("li"), SAVE, SAVE, READ]
    run(f"{site.url}/inert", plan, turns)
    assert site.notes == []


@pytest.mark.parametrize(
    "page, css, value, wrong, right",
    [
        ("price", "price", "12,50 EUR", "1250", "12.5"),
        ("clock", "at", "9 pm", "09:00", "21:00"),
        ("date", "since", "31 May 2027 (Monday)", "2027-01-31", "2027-05-31"),
    ],
)
def test_another_value_in_the_right_form_is_no_repair(site, page, css, value, wrong, right):
    plan, field = [step(1, "input", value), *PLAN[1:]], at("elem_1", css)
    no, yes = (own("input", f"input id={css}", text=text) for text in (wrong, right))
    run(f"{site.url}/{page}", plan, [field, no, SAVE, SAVE, SAVE, SAVE, MARK, OUT])
    assert site.notes == []
    found, _ = run(f"{site.url}/{page}", plan, [field, no, SAVE, yes, SAVE, MARK, OUT])
    assert site.notes == [f"sent|{right}", "marked"]
    assert found["elem_1"]["typed_value"] == right


@pytest.mark.parametrize(
    "then, sent",
    [
        (["big", "ok"], ["sent|Large - $5"]),
        (["huge", "big", "ok"], ["sent|Large - $5"]),
        (["big", "huge", "ok"], []),
        (["big", "none"], []),
    ],
)
def test_a_choice_that_shows_only_after_the_list_s_own_button(site, then, sent):
    plan = [step(1, "select", "Large"), step(2, "click"), step(3, "get_text")]
    tags = {"big": "li", "huge": "li", "ok": "button", "none": "button"}
    acts = [click(f"{tags[i]} id={i}") for i in then]
    turns = [at("elem_1", "size"), SAVE, click("input id=size"), *acts, SAVE, SAVE, SAVE, READ]
    run(f"{site.url}/apply", plan, turns)
    assert site.notes[:1] == sent


@pytest.mark.parametrize(
    "then, sent", [("more", []), ("none", []), ("ok", ["sent|Large size - $5"])]
)
def test_another_button_of_the_list_counts_only_when_the_field_shows_the_choice(site, then, sent):
    plan = [step(1, "select", "Large size"), step(2, "click"), step(3, "get_text")]
    acts = [click("input id=size"), click("li id=big"), click(f"button id={then}")]
    run(f"{site.url}/reset", plan, [at("elem_1", "size"), SAVE, *acts, SAVE, SAVE, SAVE, READ])
    assert site.notes[:1] == sent


@pytest.mark.parametrize("typed, sent", [("", []), ("2", ["sent|2"])])
def test_a_number_in_words_counts_only_by_what_the_agent_typed(site, typed, sent):
    plan = [step(1, "input", "two"), *PLAN[1:]]
    acts = [own("input", "input id=many", text=typed)] if typed else []
    turns = [at("elem_1", "many"), SAVE, *acts, SAVE, SAVE, SAVE, MARK, OUT]
    run(f"{site.url}/quantity", plan, turns)
    assert site.notes[:1] == sent


@pytest.mark.parametrize("nexts, sent", [(0, []), (1, ["sent|18/03/2027"])])
def test_the_right_day_of_another_month_is_no_repair(site, nexts, sent):
    plan = [step(1, "input", "18 March 2027"), step(2, "click"), step(3, "get_text")]
    acts = [click("button id=cal"), *[click("button id=next")] * nexts, click("button id=d18")]
    run(f"{site.url}/month", plan, [at("elem_1", "day"), *acts, SAVE, SAVE, SAVE, READ])
    assert site.notes[:1] == sent


def test_a_locked_field_that_keeps_its_old_text_is_not_repaired(site):
    plan = [step(1, "input", "Bob"), *PLAN[1:]]
    again = own("input", "input id=who", text="Bob")
    run(
        f"{site.url}/locked",
        plan,
        [at("elem_1", "who"), again, SAVE, SAVE, SAVE, SAVE, MARK, OUT],
    )
    assert site.notes == []


def test_a_failed_step_that_is_looked_up_again_can_still_be_repaired(site):
    """The second call found the step refused already: what the page showed before the first try must stay readable."""
    plan, terms = [step(1, "check"), *PLAN[1:]], at("elem_1", "terms")
    turns = [terms, {"wait": {"seconds": 1}}, terms, click("input id=terms"), SAVE, MARK, OUT]
    run(f"{site.url}/box", plan, turns)
    assert site.notes == ["sent|true", "marked"]


@pytest.mark.parametrize(
    "value, kind, same, other",
    [
        ("1,500", "number", ["1500", "1.5"], ["15", "150"]),
        ("12,50", "number", ["12.5", "12.50"], ["1250", "125"]),
        ("1.500,00 €", "number", ["1500"], ["150000", "1.5"]),
        ("-5", "number", ["-5"], ["5"]),
        ("1250", "text", ["1,250.00", "$1,250.00", "1 250"], ["12.50", "1251"]),
        ("0117 555 0400", "text", ["(0117) 555-0400", "01175550400"], ["(0117) 555-0401"]),
        ("New York", "text", ["new york", "New York, NY"], ["York", "Newark"]),
        ("9 am", "time", ["09:00"], ["21:00", "09:30"]),
        ("12:15 a.m.", "time", ["00:15"], ["12:15"]),
        ("11 o'clock", "text", ["11:00", "11:00 AM"], ["13:00"]),
        (
            "4 January 2027",
            "text",
            ["04/01/2027", "Jan 4, 2027", "4.1.27"],
            ["04/02/2027", "5/1/2027"],
        ),
        (
            "4 January 2027 at 9 am",
            "datetime-local",
            ["2027-01-04T09:00"],
            ["2027-01-04T21:00", "2027-02-04T09:00"],
        ),
        ("March 2027", "month", ["2027-03"], ["2027-04"]),
        ("week 12 of 2027", "week", ["2027-W12"], ["2027-W13"]),
        ("week 40 of 2027", "week", ["2027-W40"], ["2027-W41"]),
        ("red", "color", ["#ff0000"], []),  # nobody can tell: taken as it is
        ("today", "date", ["2027-01-02"], []),
        ("noon", "time", ["12:00"], []),
        ("two", "number", ["2"], []),
        # three groups of digits are no date
        ("555-123-4567", "number", ["5551234567"], ["5551234568"]),
        ("555-123-4567", "text", ["(555) 123-4567"], ["(555) 123-4568"]),
        ("123-45-6789", "number", ["123456789"], ["123456780"]),
        ("$1250.00", "number", ["1250", "1250.00"], ["125000", "12.5"]),
        ("3 items", "number", ["3"], ["4"]),
        ("50000 rupees", "number", ["50000"], ["5000"]),
        ("2.30 pm", "time", ["14:30"], ["02:30"]),
        ("18/03/27", "date", ["2027-03-18"], ["2027-03-19", "2026-03-18"]),
        ("25 December", "date", ["2027-12-25"], ["2027-12-24"]),
        ("12/27", "month", ["2027-12"], ["2027-11"]),
        ("27 March", "date", ["2027-03-27"], ["2027-03-01"]),
        ("December", "month", ["2027-12"], ["2027-03"]),
        ("01/01/2027", "text", ["1 Jan 2027"], ["31/01/2027"]),
    ],
)
def test_what_is_another_form_of_the_same_value(value, kind, same, other):
    assert [t for t in same if not step_truth.same_value(t, value, kind)] == []
    assert [t for t in other if step_truth.same_value(t, value, kind)] == []


@pytest.mark.parametrize(
    "value, wrong",
    [
        ("4 May 2027", "2027-06-04"),
        ("3 April 2027", "2027-03-04"),
        ("Monday, 4 May 2027", "2027-06-04"),
        ("01/01/2027", "2027-01-31"),
    ],
)
def test_another_month_or_day_and_month_exchanged_is_no_repair(value, wrong):
    assert swapped({"list": False, "type": "date", "shown": wrong}, value)


@pytest.mark.parametrize(
    "value", ["18.03.2027 10:00", "20270318", "03/18/2027", "18/03/27", "2027-18-03"]
)
def test_the_right_day_is_a_repair_however_the_request_writes_it(value):
    state = {"list": False, "type": "date", "shown": "2027-03-18"}
    assert not swapped(state, value)


@pytest.mark.parametrize(
    "value, options, right",
    [
        ("Large", ["Small - $3", "Large - $5", "Extra Large - $7"], [1]),
        ("Economy", ["Economy", "Economy Plus", "Premium Economy"], [0]),
        ("Pune", ["Pune, Maharashtra", "Pune Airport", "Mumbai"], [0, 1]),
        ("Pune, India", ["Pune (IN)", "Mumbai (IN)"], [0]),
    ],
)
def test_the_option_the_request_means(value, options, right):
    counted = [
        n
        for n, option in enumerate(options)
        if step_truth.best_option(option, options[:n] + options[n + 1 :], value)
    ]
    assert counted == right


def test_a_typing_step_repaired_in_a_self_made_list_is_a_choice_in_the_finished_test(site):
    plan = [step(1, "input", "11 o'clock"), step(2, "click"), step(3, "get_text")]
    last = find("elem_3", candidate_locator="id=save", expected_text="Save")
    face = click("div id=tod")
    turns = [at("elem_1", "tod"), SAVE, face, SAVE, face, click("li"), SAVE, last]
    found, _ = run(f"{site.url}/time", plan, turns)
    assert (site.notes, found["elem_1"]["chosen"]) == (["sent|11:00"], "11:00")


def test_a_day_picked_in_a_calendar_is_no_option_of_a_list(site):
    plan = [step(1, "input", "18 March 2027"), step(2, "click"), step(3, "get_text")]
    last = find("elem_3", candidate_locator="id=save", expected_text="Save")
    turns = [at("elem_1", "day"), SAVE, click("button id=cal"), click("button id=d18"), SAVE, last]
    found, _ = run(f"{site.url}/icon", plan, turns)
    assert site.notes == ["sent|2027-03-18"] and "chosen" not in found["elem_1"]


def test_an_option_that_shows_a_secret_is_not_told(site):
    plan = [step(1, "select", "Pune, India"), step(2, "click"), step(3, "get_text")]
    last = find("elem_3", candidate_locator="id=save", expected_text="Save")
    turns = [at("elem_1", "city"), SAVE, click("input id=city"), click("li"), SAVE, last]
    found, _ = run(f"{site.url}/city", plan, turns, secrets={"PW": "Pune (IN)"})
    assert site.notes == ["sent|Pune (IN)"] and "option_label" not in found["elem_1"]


def test_the_last_step_of_the_plan_is_repaired_too(site):
    plan = [step(1, "get_text"), step(2, "input", "18 mars 2027")]
    first = find("elem_1", candidate_locator="id=out", expected_text="8 rows")
    date = at("elem_2", "since")
    found, seen = run(f"{site.url}/date", plan, [first, date, RIGHT, date])
    assert found["elem_2"]["typed_value"] == "2027-03-18"
    assert told(seen, "type '18 mars 2027' in the form it takes")
    assert "held_steps" not in found["elem_2"]


def test_the_run_ends_with_the_repair_of_its_last_step(site):
    """Nothing more is pressed, and nobody asks for an element that its own choice took away."""
    first = find("elem_1", candidate_locator="id=out", expected_text="8 rows")
    date, pen = at("elem_2", "since"), at("elem_2", "pen")
    blue = own("select_dropdown", "select id=pen", text="Blue pen")
    for page, value, turns in (
        ("date", "18 mars 2027", [date, RIGHT, click("button id=mark"), *[date] * 5]),
        ("goes", "Blue", [pen, blue, *[pen] * 5]),
    ):
        plan = [step(1, "get_text"), step(2, "select" if page == "goes" else "input", value)]
        found, seen = run(f"{site.url}/{page}", plan, [first, *turns])
        assert len(seen) == 3 and "marked" not in site.notes, page
        assert found["elem_2"]["found"] and "held_steps" not in found["elem_2"]


def test_a_time_picked_beside_its_field_is_typed_in_the_finished_test(site):
    plan = [step(1, "input", "11 o'clock"), step(2, "click"), step(3, "get_text")]
    last = find("elem_3", candidate_locator="id=save", expected_text="Save")
    turns = [at("elem_1", "at"), SAVE, click("input id=at"), click("li"), SAVE, last]
    found, _ = run(f"{site.url}/times", plan, turns)
    assert site.notes == ["sent|11:00"] and "chosen" not in found["elem_1"]
    assert found["elem_1"]["typed_value"] == "11:00"


def test_the_last_step_is_tried_three_more_times_then_the_run_ends(site):
    plan = [step(1, "get_text"), step(2, "input", "18 mars 2027")]
    first = find("elem_1", candidate_locator="id=out", expected_text="8 rows")
    found, seen = run(f"{site.url}/date", plan, [first, *[at("elem_2", "since")] * 9])
    assert len(seen) == 5  # the read, our try and three more
    assert found["elem_2"]["found"] and "held_steps" not in found["elem_2"]


def test_a_last_option_the_list_does_not_offer_ends_the_run_too(site):
    plan = [step(1, "get_text"), step(2, "select", "Gold")]
    first = find("elem_1", candidate_locator="id=out", expected_text="8 rows")
    _, seen = run(f"{site.url}/pens", plan, [first, *[at("elem_2", "pen")] * 9])
    assert len(seen) == 5


@pytest.mark.parametrize(
    "text, value",
    [
        ("415-212-2027", "212-415-2027"),  # phone numbers
        ("2027-04-05", "4 May 2027"),
        ("2027-05-04", "2027-04-05"),
        ("2027-05-04 09:00", "5 April 2027 9 am"),
        ("20-15-2027", "15-20-2027"),  # no month among them
        ("212-10-2027", "10-212-2027"),  # no day
        ("2027-04-01 to 2027-04-05", "4 May 2027"),
    ],
)
def test_the_same_digits_in_another_order_are_another_value(text, value):
    assert not same_value(text, value, "text")
    assert not same_value(text, value, "datetime-local")


@pytest.mark.parametrize(
    "text, value",
    [
        ("05/04/2027", "4 May 2027"),
        ("4.5.2027", "4 May 2027"),
        ("2027-05-04", "4 May 2027"),
        ("04/05/2027", "2027-05-04"),
        ("05/2027", "May 2027"),
        ("(212) 415-2027", "212-415-2027"),
        ("2027-05-01 to 2027-05-04", "4 May 2027"),  # a field that shows a range
        ("2027-12-31", "2027-31-12"),
    ],
)
def test_a_date_or_a_phone_number_written_in_another_way_is_the_same(text, value):
    assert same_value(text, value, "text")
