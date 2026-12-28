"""What opens on focus or on a mouse press opens after our click and the agent's, wherever the element is (real_click.py).

Not in CI (the file's name): whole browser-use sessions. test_real_click.py holds what runs everywhere.
"""

import pytest

from tests.test_agent.live_run import click, find, local_site, run

pytestmark = [pytest.mark.integration, pytest.mark.live]

# A field that opens its calendar on focus only, as jQuery UI's date picker does, and one that opens it on a mouse press.
FIELD = """<div id=place></div><script>
const html = `<p style="height:90px">Date</p><input id=day placeholder="Pick a day">
  <button id=menu>Choose</button><div id=cal hidden><button id=d20>20</button></div>`;
const wire = (root) => {
  root.innerHTML = html;
  const get = (id) => root.querySelector('#' + id);
  get('day').addEventListener('focus', () => { note('focus'); get('cal').hidden = false; });
  get('menu').addEventListener('mousedown', () => { note('press'); get('cal').hidden = false; });
  get('d20').addEventListener('click', (e) => note('picked ' + e.isTrusted));
};
%s
</script>"""
PLAIN = FIELD % "wire(document.getElementById('place'));"
SHADOW = FIELD % "wire(document.getElementById('place').attachShadow({mode: 'open'}));"
AROUND = "<div style='height:{top}px'>Top</div><iframe id=inner src='{src}' style='margin-left:400px;width:600px;height:400px;border:7px solid'></iframe>{more}"
COVER = "<div style='position:fixed;inset:0;background:#fffc'>A cover</div>"
PAGES = {
    "/plain": PLAIN,
    "/shadow": SHADOW,
    "/frame": AROUND.format(top=300, src="/plain", more=""),
    "/shadow-in-frame": AROUND.format(top=300, src="/shadow", more=""),
    "/scrolled": AROUND.format(top=2500, src="/plain", more="<div style='height:2000px'>End</div>"),
    "/other-site": AROUND.format(top=300, src="http://localhost:{port}/plain", more=""),
    "/frame-in-frame": AROUND.format(top=100, src="/frame-low", more=""),
    "/frame-low": "<iframe id=deep src=/plain style='margin-left:60px;width:500px;height:300px'></iframe>",
    "/covered": AROUND.format(top=300, src="/plain", more=COVER),
}
DAY = [{"id": "elem_1", "action": "click"}]


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")


@pytest.fixture
def site():
    with local_site(PAGES) as state:
        yield state


@pytest.mark.parametrize("page", ["plain", "shadow", "frame", "shadow-in-frame", "scrolled"])
@pytest.mark.parametrize("field, note", [("input", "focus"), ("button", "press")])
def test_our_click_opens_it_and_the_day_is_found(site, page, field, note):
    text = {"input": "Pick a day", "button": "Choose"}[field]
    elements = [{"id": "elem_1", "action": "click"}, {"id": "elem_2", "action": "click"}]

    def the_20(shown):
        line = next(n for n, row in enumerate(shown.split("\n")) if row.strip() == "20")
        return find("elem_2", expected_text="20", element_index=_number(shown, line))(shown)

    found, _ = run(
        f"{site.url}/{page}", elements, [find("elem_1", field, expected_text=text), the_20]
    )
    assert note in site.notes
    assert found["elem_1"]["found"] and found["elem_2"]["found"], found["elem_2"].get("error")
    assert "picked true" in site.notes


def _number(shown, line):
    above = shown.split("\n")[line - 1]
    return int(above.split("[", 1)[1].split("]", 1)[0])


@pytest.mark.parametrize(
    "page",
    ["plain", "shadow", "frame", "shadow-in-frame", "scrolled", "other-site", "frame-in-frame"],
)
@pytest.mark.parametrize("field, note", [("input", "focus"), ("button", "press")])
def test_the_agents_click_opens_it(site, page, field, note):
    run(f"{site.url}/{page}", DAY, [click(field)])
    assert site.notes == [note]


def test_a_covered_element_still_gets_the_script_click(site):
    """A mouse click would land on the cover: nothing is pressed or focused, as before."""
    run(f"{site.url}/covered", DAY, [click("input")])
    assert site.notes == []
