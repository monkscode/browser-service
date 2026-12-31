"""One line of a cell that holds several, through the registered action on real Chromium.

Run 71a546d9: the cell "Mass" holds a list of three masses. The agent named the cell by its number and the text of one
line; that was refused, so it sent the whole cell's text and three different reads got the cell's one address.

    pytest tests/test_agent/test_line_of_a_cell_live.py -m fixture
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

MASSES = (
    "Propulsion Module: 2148 kg",
    "Lander Module: 1752 kg including Rover of 26 kg",
    "Total: 3900 kg",
)


def sheet(lines, more=""):
    return (
        "<table class='facts'><tbody><tr><td>4.</td><td>Orbit</td><td>100 km</td></tr>"
        f"<tr><td>5.</td><td>Mass</td><td class='v'>{lines}</td></tr></tbody></table>{more}"
    )


CELL = "tr:nth-child(2) > td.v"
LIST = "<ol>" + "".join(f"<li>{m}</li>" for m in MASSES) + "</ol>"
# the agent's point lies elsewhere in the cell, or, on a long page, outside the view
FAR = "<div style='height:1600px'></div>"


async def _read(page, text, words="mass value cell in the table", at=CELL):
    steps = [{"id": "elem_1", "action": "get_text", "description": words, "group": False}]
    service = Service(page, steps, index={5: at})
    return await service.call(at, element_index=5, expected_text=text)


@pytest.mark.parametrize("above", ["", FAR], ids=["in-view", "below-the-view"])
async def test_each_line_gets_its_own_address(above):
    async with open_page(above + sheet(LIST)) as page:
        places = []
        for mass in MASSES:
            result = await _read(page, mass)
            assert found(result), result.error
            places.append(shipped(result))
            assert "kg" not in places[-1]
            assert await page.locator(places[-1]).inner_text() == mass
        assert len(set(places)) == 3


@pytest.mark.parametrize(
    "lines, more, text",
    [
        (LIST, f"<p>{MASSES[2]}</p>", MASSES[2]),
        ("<ol><li>12 kg</li><li>12 kg</li></ol>", "", "12 kg"),
        ("<br>".join(MASSES), "", MASSES[2]),
        ("<ol><li>12 kg</li><li hidden>14 kg</li></ol>", "", "14 kg"),
        ("<select><option>12 kg</option><option>14 kg</option></select>", "", "14 kg"),
        ("<ol><li>12 kg</li><li>14 kg</li></ol>", "", "4 kg"),
    ],
    ids=["elsewhere-too", "twice", "no-element", "hidden", "an-option", "a-part-of-it"],
)
async def test_a_line_that_is_not_the_only_one_stays_refused(lines, more, text):
    async with open_page(FAR + sheet(lines, more)) as page:
        assert not found(await _read(page, text))


@pytest.mark.parametrize("at", [f"{CELL} > ol", "table", "tbody"])
async def test_a_pointed_list_is_not_narrowed_to_its_line(at):
    async with open_page(FAR + sheet(LIST)) as page:
        assert not found(await _read(page, MASSES[0], words="the masses", at=at))


async def test_the_whole_cell_stays_the_cell():
    async with open_page(sheet(LIST)) as page:
        result = await _read(page, " ".join(MASSES))
        assert await page.locator(shipped(result)).get_attribute("class") == "v"
