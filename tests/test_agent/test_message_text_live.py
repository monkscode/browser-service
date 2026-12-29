"""The words of a message the test must check, when the request does not say them (``wants_text``), on real Chromium.

browser-service answers ``page_text`` only when they are the message's own words and will be again tomorrow as far as the
page can tell: NLRF writes them into the test, so another text would make a right test fail.

    pytest tests/test_agent/test_message_text_live.py -m integration
"""

import html as markup
import logging

import pytest

from browser_service.agent.registration import _message_text
from tests.test_agent.page_service import Service, found, open_page

pytestmark = pytest.mark.integration

FORM = '<h1>Contact</h1><input id=name><input id=pass type=password><button id=go onclick="{js}">Send</button>'
SHOWS = "document.body.insertAdjacentHTML('beforeend', `<div id=flash>{html}</div>`)"
THANKS = "Thanks for getting in touch Anna Berg!"


def message(**more):
    return {
        "id": "elem_9",
        "action": "get_text",
        "description": "success message box",
        "wants_text": True,
        **more,
    }


def said(result):
    return (result.metadata or {}).get("page_text")


async def _call(service, at, element_id):
    frame, _, address = at.rpartition(" >>> ")
    service.index = {5: at, **({6: frame} if frame else {})}
    return await service.call(at, element_id, element_index=5, candidate_locator=f"css={address}")


async def _read(html, at="#flash", acts=(), element=None, secrets=None):
    """The answer for the message at ``at``, after the steps ``acts``: (their element, its address)."""
    elements = [spec for spec, _ in acts] + [element or message()]
    async with open_page(html) as page:
        service = Service(page, elements, secrets=secrets)
        for spec, address in acts:
            assert found(await _call(service, address, spec["id"]))
        result = await _call(service, at, "elem_9")
        assert found(result), result
        return said(result)


def typing(text, address="#name", number=1):
    return (
        {"id": f"elem_{number}", "action": "input", "description": "field", "value": text},
        address,
    )


SEND = ({"id": "elem_5", "action": "click", "description": "send button"}, "#go")


async def test_the_words_are_given_only_when_nlrf_asks(caplog):
    page = "<div id=flash>You logged into a secure area!</div>"
    with caplog.at_level(logging.INFO):
        assert await _read(page) == "You logged into a secure area!"
        for element in (message(wants_text=False), message(wants_text="true")):
            assert await _read(page, element=element) is None
    assert not [
        r
        for r in caplog.records
        if "secure area" in r.getMessage() and "message-text" in r.getMessage()
    ]


async def test_a_message_that_comes_with_our_click():
    page = FORM.format(js=SHOWS.format(html="Your message was sent"))
    assert await _read(page, acts=[SEND]) == "Your message was sent"


async def test_what_the_test_typed_is_cut_out():
    page = FORM.format(js=SHOWS.format(html=THANKS))
    acts = [typing("anna  berg"), typing("Sup3rPass", "#pass", 2), SEND]
    assert await _read(page, acts=acts) == "Thanks for getting in touch {typed}!"
    page = FORM.format(js=SHOWS.format(html="Your password is Sup3rPass now"))
    assert await _read(page, acts=acts) == "Your password is {typed} now"


@pytest.mark.parametrize("blank", ["  ", "\u00a0 ", "<br>"], ids=["two", "no-break", "line"])
async def test_a_typed_text_with_other_blanks_between_its_words(blank):
    """The page shows them as they are."""
    js = SHOWS.format(html=f"Thanks anna{blank}berg!").replace(
        "id=flash", "id=flash style='white-space:pre-wrap'"
    )
    page = FORM.format(js=markup.escape(js))
    assert await _read(page, acts=[typing("Anna Berg"), SEND]) == "Thanks {typed}!"
    longer = page.replace("berg!", "bergers!")
    assert await _read(longer, acts=[typing("Anna Berg"), SEND]) is None


@pytest.mark.parametrize("html", ["Hello Annabel", "Welcome xAnnax"])
async def test_a_typed_value_inside_a_longer_word_leaves_nothing_sure(html):
    assert await _read(FORM.format(js=SHOWS.format(html=html)), acts=[typing("Anna"), SEND]) is None


async def test_a_text_typed_by_a_later_step_of_the_agent_is_cut_out_too():
    first = typing("Bob")
    first[0]["then"] = ['type "Carla" into it']
    page = FORM.format(js=SHOWS.format(html="Thank you, Carla"))
    assert await _read(page, acts=[first, SEND]) == "Thank you, {typed}"


async def test_a_text_with_a_stored_secret_is_not_given():
    page = "<div id=flash>Your key is q7-secret-value-Z</div>"
    assert await _read(page, secrets={"KEY": "q7-secret-value-Z"}) is None
    assert await _read(page, secrets={"KEY": "another-one"}) == "Your key is q7-secret-value-Z"


async def test_a_text_that_changes_within_a_second_is_not_given():
    """The page's clock starts at its load; the find itself takes part of the time."""
    page = "<div id=flash>Saving</div><script>setInterval(() => { flash.textContent += '.' }, 300)</script>"
    assert await _read(page) is None


@pytest.mark.parametrize("before", ["Send us a message", "SEND us a<b> message</b>"])
async def test_a_text_that_stood_there_before_our_click_is_no_answer_to_it(before):
    page = f"<h3 id=flash>{before}</h3>" + FORM.format(js="1")
    assert await _read(page, acts=[SEND]) is None
    assert await _read(page) is not None  # nothing was done before: it is what the page says


@pytest.mark.parametrize(
    "kept, given",
    [
        ([(1, "<p>Sent</p>"), (2, "<p>Other</p>")], None),  # our last action was in another tab
        ([(1, "<p>Form</p>"), (2, "<p>Sent</p>")], "Sent"),
        ([(1, None), (2, "<p>Other</p>")], None),  # this tab's page was not kept
        ([(2, "<p>Other</p>")], "Sent"),  # our action opened this tab
        ([(2, "<p>Sent</p>")], None),
    ],
    ids=["old-here", "old-there", "gap", "new-tab", "new-tab-old-words"],
)
async def test_the_page_before_is_the_one_of_this_tab(kept, given):
    async with open_page("<p id=flash>Sent</p>") as page:
        assert await _message_text(page, 1, "#flash", None, set(), {}, kept) == given


async def test_the_heading_the_click_turned_into_the_message():
    js = "flash.textContent = 'Thanks for getting in touch'"
    page = "<h3 id=flash>Send us a message</h3>" + FORM.format(js=js)
    assert await _read(page, acts=[SEND]) == "Thanks for getting in touch"


@pytest.mark.parametrize(
    "html",
    [
        "<ul id=flash><li>Name is needed</li></ul>",
        "<div id=flash>Sent<table><tr><td>1</td></tr></table></div>",
        "<div id=flash>Your name <input value=Anna></div>",
        "<textarea id=flash>Sent</textarea>",
        "<div id=flash contenteditable>Sent</div>",
        f"<div id=flash>{'word ' * 61}</div>",
        "<div id=flash><img alt='Sent' width=9 height=9></div>",
    ],
)
async def test_a_list_a_field_a_long_or_an_empty_text_is_not_given(html):
    assert await _read(html) is None


async def test_a_message_in_a_frame_only_when_nothing_was_done_before():
    page = "<iframe id=f srcdoc='<p id=flash>All good here</p>'></iframe>" + FORM.format(js="1")
    assert await _read(page, at="#f >>> #flash") == "All good here"
    assert await _read(page, at="#f >>> #flash", acts=[SEND]) is None


async def test_a_step_that_acts_on_the_element_is_never_asked():
    page = FORM.format(js="1")
    async with open_page(page) as opened:
        service = Service(opened, [{**SEND[0], "wants_text": True}])
        result = await _call(service, "#go", "elem_5")
    assert found(result) and said(result) is None
