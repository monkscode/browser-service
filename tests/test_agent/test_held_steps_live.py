"""After a step that did not take nothing later is pressed or typed: it is repaired first, else the run only looks.

Real browser and browser-use Agent, scripted model. The page tells on itself: every press and every record that changes is
a note. On 1.0.89 Save went out with the empty date, and the model's own click opened another record.

    pytest tests/test_agent/test_held_steps_live.py -m fixture
"""

import re

import pytest

from browser_service.agent.step_truth import swapped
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
    "/price": FORM.format(fields="<input id=price type=number>") + REST,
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
    run(f"{site.url}/city", plan, turns)
    assert site.notes == ["sent|Pune (IN)"]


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


@pytest.mark.parametrize("value", ["18.03.2027 10:00", "20270318", "03/18/2027", "18/03/27"])
def test_the_right_day_is_a_repair_however_the_request_writes_it(value):
    state = {"list": False, "type": "date", "shown": "2027-03-18"}
    assert not swapped(state, value)
