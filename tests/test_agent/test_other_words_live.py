"""A pointed field whose own words are not the words sent ("Save" sent, the number of the Email field), through
the registered action on real Chromium. It shipped, unverified; in the stored runs that was 18 times another
element. Now it ships no step but a typing or a select step, and the reply says what the field shows.

The other direction: a field without words of its own, and every field that shows the words somewhere (its
label, its options, its row, the caption beside it), ships as before.

    pytest tests/test_agent/test_other_words_live.py -m fixture
"""

import logging

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

SAVE = (
    "<p id=state>Not saved</p><button id=save onclick=\"state.textContent='Saved'\">Save</button>"
)


def tom(label="<label for=country-ts-control>Country</label>"):
    """The page Tom Select draws for <select id=country>, India picked."""
    return (
        f"<div class=form-group>{label}<select id=country class='tomselected ts-hidden-accessible' "
        "style='position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)'>"
        "<option value=in selected>India</option><option value=fr>France</option></select>"
        "<div class='ts-wrapper single has-items'><div class=ts-control style='width:300px;height:30px'>"
        "<div class=item data-value=in>India</div>"
        "<input type=text id=country-ts-control role=combobox style='width:80px'></div></div></div>"
    )


EMAIL = "<label for=email>Email</label><input id=email>"
BOX = "<input type=checkbox id=remember><label for=remember>Remember me</label>"
DATE = "<label for=from>From date</label><input id=from class=flatpickr-input>"
STATUS = "<div class=note>Order shipped</div>"
LONG = "<label for=land>Land</label><select id=land>%s</select>" % "".join(
    f"<option>{name}</option>" for name in [f"Country number {i}" for i in range(200)] + ["India"]
)


def step(action="click", **more):
    return [{"id": "elem_1", "action": action, "description": "the one the step means", **more}]


@pytest.mark.parametrize(
    "field, at, shows",
    [
        (EMAIL, "#email", "Email"),
        (BOX, "#remember", "Remember me"),
        (DATE, "#from", "From date"),
        (tom(), "#country-ts-control", "Country"),
        (LONG, "#land", "Country number 0"),
        ("<input type=submit id=stop value=Cancel>", "#stop", "Cancel"),
        ("<button>Save</button><input id=after placeholder=Phone>", "#after", "Phone"),
    ],
    ids=["field", "checkbox", "date", "tom-select", "select", "submit", "after-a-button"],
)
@pytest.mark.parametrize("save", [SAVE, ""], ids=["words-on-the-page", "words-nowhere"])
async def test_a_field_with_other_words_does_not_ship_a_click(field, at, shows, save):
    async with open_page(field + save) as page:
        service = Service(page, step(), index={5: at, 6: "#save"} if save else {5: at})
        result = await service.call(at, element_index=5, expected_text="Save")
        assert not found(result), shipped(result)
        # what the agent reads: what the field shows, and both ways on
        assert "shows" in result.extracted_content and shows in result.extracted_content
        assert "'Save'" in result.extracted_content and not result.is_done
        if save:
            assert await page.inner_text("#state") == "Not saved"
            # the second try with the number that shows the words
            again = await service.call("#save", element_index=6, expected_text="Save")
            assert found(again) and await page.inner_text("#state") == "Saved"


@pytest.mark.parametrize(
    "page_html",
    [
        "<div><b nlrf-secret>hush-7</b><input id=pin placeholder=Pin></div>",
        "<label for=pin>Pin <b nlrf-secret>hush-7</b></label><input id=pin>",
        "<p id=cap>Pin <b nlrf-secret>hush-7</b></p><input id=pin aria-labelledby=cap>",
        "<p>Pin</p><input id=pin placeholder=Pin aria-labelledby=cap><b id=cap nlrf-secret>hush-7</b>",
    ],
    ids=["beside", "in-the-label", "in-the-caption", "is-the-caption"],
)
async def test_a_secret_around_the_field_is_never_repeated(page_html, caplog):
    with caplog.at_level(logging.DEBUG):
        async with open_page(page_html) as page:
            service = Service(page, step(), index={5: "#pin"})
            result = await service.call("#pin", element_index=5, expected_text="Save")
    assert "Pin" in result.extracted_content
    assert "hush-7" not in str(result)
    assert not [r.getMessage() for r in caplog.records if "hush-7" in r.getMessage()]


async def test_an_agent_that_means_the_field_gets_it_on_the_second_try():
    for own in ({"expected_text": "Email"}, {}):
        async with open_page(EMAIL + SAVE) as page:
            service = Service(page, step(), index={5: "#email"})
            assert not found(await service.call("#email", element_index=5, expected_text="Save"))
            assert found(await service.call("#email", element_index=5, **own))


async def test_the_same_call_again_closes_this_element_only():
    """The second and the third try: the element is recorded as not found, the next step goes on."""
    both = step() + [{"id": "elem_2", "action": "click", "description": "the save button"}]
    async with open_page(EMAIL + SAVE) as page:
        service = Service(page, both, index={5: "#email", 6: "#save"})
        said = [
            await service.call("#email", element_index=5, expected_text="Save") for _ in range(3)
        ]
        assert not any(found(r) or r.is_done for r in said)
        assert "shows 'Email'" in said[0].extracted_content
        assert "not found" in said[-1].extracted_content.lower()
        assert said[-1].error is None  # browser-use ends a run after 5 errors in a row
        assert found(await service.call("#save", "elem_2", element_index=6, expected_text="Save"))


@pytest.mark.parametrize("locate_only", [False, True], ids=["read", "wait"])
async def test_a_read_or_a_wait_for_other_words_is_not_the_field(locate_only):
    """A wait asks where the words are: since 26 Dec 2026 it finds them at once. A read asks the agent."""
    async with open_page(EMAIL + STATUS) as page:
        spec = step("get_text", locate_only=locate_only)
        service = Service(page, spec, index={5: "#email", 6: ".note"})
        result = await service.call("#email", element_index=5, expected_text="Order shipped")
        if locate_only:
            assert await page.locator(shipped(result)).inner_text() == "Order shipped"
            return
        assert not found(result) and "Email" in result.extracted_content
        again = await service.call(".note", element_index=6, expected_text="Order shipped")
        assert await page.locator(shipped(again)).inner_text() == "Order shipped"


ROW = "<table><tr><td>%s</td><td>%s</td></tr><tr><td>Jones</td><td><input id=q2></td></tr></table>"
SEARCH = "<input id=find placeholder='Search for products, brands and more'>"
RIGHT = {
    # a step that types or selects: the words may be the value
    "typing": (EMAIL, "#email", "ann@example.com", "input"),
    "select-an-option": (LONG, "#land", "India", "select"),
    "select-by-a-caption": ("<b>State</b>" + LONG, "#land", "State", "select"),
    # the field shows the words
    "own-label": (EMAIL, "#email", "email", "click"),
    "a-far-option": (LONG, "#land", "India", "click"),
    "cut-off": (SEARCH, "#find", "Search for products, bra...", "click"),
    "own-value": ("<input id=n value='Ann Lee'>", "#n", "Ann Lee", "get_text"),
    # no words of its own: nothing speaks against it
    "bare-field": ("<p>x</p><input id=bare>", "#bare", "First name", "click"),
    "bare-checkbox": (
        "<div><input type=checkbox id=c1><a href=#>x</a></div>",
        "#c1",
        "News",
        "click",
    ),
    # only a typed value: that is no name
    "typed-value": ("<input id=last value=Lee>", "#last", "Last name", "click"),
    "todays-date": ("<input id=day type=date value=2026-12-26>", "#day", "Start", "click"),
    # the words stand around it
    "its-row": (ROW % ("Smith", "<input type=checkbox id=c aria-label='Select row'>"), "#c")
    + ("Smith", "click"),
    "field-in-its-row": (
        ROW % ("Quantity", "<input id=q placeholder=0>"),
        "#q",
        "Quantity",
        "click",
    ),
    "caption-beside": ("<div><b>Country</b> <input id=c placeholder=Choose></div>", "#c")
    + ("Country", "click"),
    "label-of-nothing-in-a-flat-form": (
        "<form><label>Name</label><input id=n placeholder='Your text'><label>Town</label>"
        "<input id=t placeholder='Your text'></form>",
        "#t",
        "Town",
        "click",
    ),
    "drawn-dropdown-in-a-toolbar": (
        "<div><span>Sort</span><button id=s role=combobox>Newest</button><button>Filter</button></div>",
        "#s",
        "Sort",
        "click",
    ),
    "drawn-dropdown-under-its-caption": (
        "<div><b>Country</b><button id=c role=combobox>Choose</button>"
        "<select aria-hidden=true tabindex=-1><option>x</option></select></div>",
        "#c",
        "Country",
        "click",
    ),
    "tom-its-label": (tom(), "#country-ts-control", "Country", "click"),
    "tom-its-picked-value": (tom(), "#country-ts-control", "India", "click"),
    "tom-drawn-control": (tom(), ".ts-control", "India", "click"),
    "tom-a-caption": (tom("<b>Land</b>"), "#country-ts-control", "Land", "click"),
    # its text cannot be read, or the browser draws the words
    "password-read": (
        "<label for=p>Password</label><input type=password id=p value=abc>",
        "#p",
        "abc",
        "get_text",
    ),
    "file-button": (
        "<label for=f>Avatar</label><input type=file id=f>",
        "#f",
        "Choose File",
        "click",
    ),
}


@pytest.mark.parametrize("case", RIGHT)
async def test_the_right_field_ships_as_before(case):
    html, at, text, action = RIGHT[case]
    value = {"input": "ann@example.com", "select": "India"}.get(action)
    async with open_page(html + "<p>Other text</p>") as page:
        spec = step(action, **({"value": value} if value else {}))
        service = Service(page, spec, index={5: at})
        result = await service.call(at, element_index=5, expected_text=text)
        assert found(result), result.extracted_content
        target = await page.query_selector(at)
        hit = await page.locator(shipped(result)).element_handle()
        assert await hit.evaluate("(a, b) => a === b || a.contains(b) || b.contains(a)", target)


async def test_a_field_without_words_is_still_marked_unverified():
    async with open_page("<p>x</p><input id=bare>") as page:
        service = Service(page, step(), index={5: "#bare"})
        result = await service.call("#bare", element_index=5, expected_text="First name")
        assert result.metadata["semantic_match"] is False
