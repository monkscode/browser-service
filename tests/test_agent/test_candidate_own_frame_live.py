"""The agent's own address with the hop into its own frame is counted inside that frame (bench q09, 26 Dec 2026).

``iframe#result >>> p[contenteditable='true']`` was counted inside the frame with the hop still on: 0, and
``//body/p`` shipped. Through the registered action on real Chromium.

    pytest tests/test_agent/test_candidate_own_frame_live.py -m fixture
"""

import pytest

from tests.test_agent.page_service import Service, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

P = "p[contenteditable='true']"
BODY = '<body><p>Read me</p><p contenteditable="true">Change me</p></body>'
PAGE = (
    "<style>iframe{width:900px;height:200px}</style>"
    f"<iframe id='result' class='out' srcdoc='{BODY}'></iframe><iframe id='other' srcdoc='{BODY}'></iframe>"
)
OWN = f'iframe[id="result"] >>> {P}'


async def _type(sent, html=PAGE, at=f"iframe#result >>> {P}"):
    element = {"id": "elem_1", "action": "input", "value": "Hello", "description": "the paragraph"}
    async with open_page(html) as page:
        service = Service(
            page, [element], index={1: "iframe >> nth=0", 2: "iframe >> nth=1", 5: at}
        )
        result = await service.call(
            at, expected_text="Change me", element_index=5, candidate_locator=sent
        )
        typed = await page.frame_locator("#result").locator(P).inner_text()
        return shipped(result), typed


@pytest.mark.parametrize(
    "hop",
    [
        "iframe#result",
        "iframe.out",
        'iframe[id="result"]',
        "xpath=//iframe[1]",
        "//iframe[@id='result']",
    ],
)
async def test_its_own_frame_is_cut(hop):
    assert await _type(f"{hop} >>> {P}") == (OWN, "Hello")


async def test_without_a_hop_as_before():
    assert await _type(P) == (OWN, "Hello")


@pytest.mark.parametrize("hop", ["iframe#other", "iframe", "iframe#gone", "iframe[["])
async def test_another_frame_or_none_is_refused_as_before(hop):
    best, typed = await _type(f"{hop} >>> {P}")
    assert best and P not in best and best.startswith('iframe[id="result"] >>> ')
    assert typed == "Hello"
