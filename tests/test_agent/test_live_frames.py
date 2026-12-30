"""The parents browser-use gives the nodes of its tree lead from an element to its document and on to the frame around it: the
frame of a numbered element comes from them (_home_of), with the real Agent.

Not in CI (the file's name): whole browser-use sessions. test_frame_of_a_number_live.py holds what runs everywhere.
"""

import pytest

from tests.test_agent.live_run import find, local_site, run

pytestmark = [pytest.mark.integration, pytest.mark.live]

FIELD = (
    "<input id=who placeholder='{0}' onblur=\"note('{0} ' + this.value)\" "
    "style='position:absolute;left:40px;top:40px;width:300px;height:40px'>"
)
PAGES = {
    "/": "<h1>Shop</h1><iframe style=display:none src=/none></iframe><iframe width=700 height=300 src=/cover></iframe>"
    "<iframe width=700 height=300 src=/other></iframe>",
    "/none": "<p>Nothing</p>",
    # a frame lies over the middle of the field and holds a field at the same path
    "/cover": FIELD.format("Outer")
    + "<iframe style='position:absolute;left:100px;top:0;width:500px;height:200px' src=/advert></iframe>",
    "/advert": FIELD.format("Advert"),
    "/other": "<button onclick=\"note('pressed')\">Press</button>",
}


def test_each_number_acts_in_its_own_frame():
    elements = [
        {"id": "elem_1", "action": "input", "value": "Ann"},
        {"id": "elem_2", "action": "input", "value": "Bob"},
        {"id": "elem_3", "action": "click"},
    ]
    turns = [
        find("elem_1", "input[^>]*Outer", expected_text="Outer"),
        find("elem_2", "input[^>]*Advert", expected_text="Advert"),
        find("elem_3", "button", expected_text="Press"),
    ]
    with local_site(PAGES) as site:
        results, _ = run(site.url + "/", elements, turns)
        assert site.notes == ["Outer Ann", "Advert Bob", "pressed"]
    hops = [results[e["id"]]["best_locator"].split(" >>> ")[:-1] for e in elements]
    second, third = "iframe >> nth=1", "iframe >> nth=2"
    assert hops == [[second], [second, "iframe >> nth=0"], [third]]


FRAME = "<iframe width=400 height=160 src={0}></iframe>"
BUTTON = "<button aria-label={0} onclick=\"note('{0}')\">Go</button>"


def test_a_frame_in_a_closed_shadow_root_takes_no_place():
    """A widget draws its frame in a closed root (as a captcha does): no address counts it, so ours does not."""
    widget = "<div id=at></div><script>at.attachShadow({mode: 'closed'}).innerHTML = '<iframe src=/a></iframe>'</script>"
    pages = {"/": widget + FRAME.format("/b") + FRAME.format("/c")}
    pages |= {
        "/a": BUTTON.format("Alpha"),
        "/b": BUTTON.format("Beta"),
        "/c": BUTTON.format("Gamma"),
    }
    with local_site(pages) as site:
        results, _ = run(
            site.url + "/",
            [{"id": "elem_1", "action": "click"}],
            [find("elem_1", "button[^>]*Beta")],
        )
        assert site.notes == ["Beta"]
    assert results["elem_1"]["best_locator"].startswith("iframe >> nth=0 >>> ")


def test_a_smaller_element_over_the_middle_does_not_take_the_place_of_a_numbered_one():
    card = (
        "<div role=button tabindex=0 aria-label=Card style='position:relative;width:360px;height:120px'>"
        "<button aria-label=Like style='position:absolute;left:150px;top:40px;width:60px;height:40px'>+</button></div>"
    )
    with local_site({"/": FRAME.format("/a"), "/a": card}) as site:
        results, _ = run(
            site.url + "/", [{"id": "elem_1", "action": "click"}], [find("elem_1", "div[^>]*Card")]
        )
    assert "Card" in results["elem_1"]["best_locator"]
