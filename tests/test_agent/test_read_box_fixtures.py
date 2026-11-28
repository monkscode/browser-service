"""The read-step box rule on real Chromium: STEP A's box stays only when it is the element hit.

Two read shapes failed in production: the TodoMVC footer's "1 item left!" (a ``ul.filters`` paints over
the count, so the agent's point hits the list, and STEP A's smallest box is the whole ``section``) and
a rapidtables result (the point lands on the ``div.res`` around the ``<output>``, the box is the form).
Inline HTML, 1920x1080. Per shape: the rule's page facts (the hit is not the box, ``box_is_hit`` is
False), what the real ``find_unique_locator_action`` ships with the box kept (today's read path: not the
target) and with the box dropped (the target itself), by element identity. A control page proves the
box that IS the hit passes, and a call naming no element and no text is refused. Registration itself is
not exercised here; its branch is tested with mocks in ``test_point_box_honesty.py``.
"""

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.actions import find_unique_locator_action
from browser_service.locators.pointed_identity import _hit_at, box_is_hit, pointed_target

pytestmark = pytest.mark.integration

# registration's _extract_dom_node_attributes, read from the live DOM (browser-use's xpath shape).
ED_JS = """el => {
  const xp = []; let n = el;
  while (n && n.nodeType === 1) {
    const t = n.tagName.toLowerCase(); const p = n.parentElement;
    const same = p ? Array.from(p.children).filter(c => c.tagName === n.tagName) : [n];
    xp.unshift(same.length > 1 ? t + '[' + (same.indexOf(n) + 1) + ']' : t); n = p;
  }
  const a = k => el.getAttribute(k) || '';
  return {tagName: el.tagName.toLowerCase(), id: a('id'), className: a('class'),
          textContent: (el.textContent || '').trim(), xpath: xp.join('/'), backendNodeId: null};
}"""

TODOMVC = """
<style>
  body { margin: 0; font: 14px sans-serif }
  .footer { position: relative; padding: 10px 15px; height: 20px; text-align: center; font-size: 15px }
  .todo-count { float: left; text-align: left }
  .filters { position: absolute; left: 0; right: 0; margin: 0; padding: 0; list-style: none; text-align: center }
  .filters li { display: inline; margin: 3px 7px; padding: 3px 7px }
</style>
<section id="root" class="todoapp" style="width:550px;margin:40px auto">
  <header><h1>todos</h1><input class="new-todo" placeholder="What needs to be done?"></header>
  <ul class="todo-list" style="list-style:none;padding:0"><li><label>Buy milk</label></li></ul>
  <footer class="footer">
    <span class="todo-count"><strong>1</strong> item left!</span>
    <ul class="filters">
      <li><a href="#/">All</a></li><li><a href="#/active">Active</a></li>
      <li><a href="#/completed">Completed</a></li>
    </ul>
  </footer>
</section>"""

RAPIDTABLES = """
<style>body { margin: 0; font: 14px sans-serif } .res { padding: 40px }</style>
<form id="calcform" style="height:1300px;width:520px;margin:20px auto" onsubmit="return false">
  <input id="x" value="10"><button type="submit">Convert</button>
  <div id="result" class="result"><div class="res">
    <div>Inches</div><output id="rin">≈ 3.937008 in</output>
    <div>Feet</div><output id="rft">≈ 0.328084 ft</output>
    <div>Millimeters</div><output id="rmm">100 mm</output>
  </div></div>
</form>"""

# html, the STEP A box, the element the point hits, the read target, the agent's candidate + words,
# and where the point sits inside the hit ("centre of the target" / "inside the padding").
SHAPES = {
    "todomvc-footer": dict(
        html=TODOMVC,
        box="section#root",
        hit="ul.filters",
        target=".todo-count",
        candidate=".todo-count",
        text="1 item left!",
        point_on=".todo-count",
        inset=None,
    ),
    "rapidtables-result": dict(
        html=RAPIDTABLES,
        box="form#calcform",
        hit="div.res",
        target="#rin",
        candidate="id=rin",
        text="≈ 3.937008 in",
        point_on="div.res",
        inset=10,
    ),
}
shape = pytest.mark.parametrize("s", SHAPES.values(), ids=SHAPES.keys())


@pytest.fixture
async def page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": 1920, "height": 1080})
        page_obj = await ctx.new_page()
        try:
            yield page_obj
        finally:
            await browser.close()


async def _point(page, s):
    """The agent's point: the target's centre, or a few pixels inside the hit's corner (padding)."""
    box = await page.locator(s["point_on"]).bounding_box()
    if s["inset"] is not None:
        return (box["x"] + s["inset"], box["y"] + s["inset"])
    return (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


async def _same(page, a, b):
    return await page.evaluate("([a, b]) => a === b", [a, b])


async def _resolves_to(page, locator, selector):
    """True when ``locator`` (the shipped string) matches the element ``selector`` names."""
    shipped = await page.locator(locator).first.element_handle(timeout=2000)
    return await _same(page, shipped, await page.locator(selector).first.element_handle())


async def _read_call(page, s, **kw):
    return await find_unique_locator_action(
        element_id="elem_3",
        element_description="the value the step reads",
        expected_text=s["text"],
        candidate_locator=s["candidate"],
        action="get_text",
        page=page,
        **kw,
    )


async def _box_call(page, s):
    """Today's read path: STEP A's box kept, aimed at the box's own centre."""
    box = page.locator(s["box"])
    bb = await box.bounding_box()
    return await _read_call(
        page,
        s,
        x=int(bb["x"] + bb["width"] / 2),
        y=int(bb["y"] + bb["height"] / 2),
        element_data=await box.evaluate(ED_JS),
        vision_point=tuple(int(v) for v in await _point(page, s)),
    )


@shape
async def test_the_point_hits_a_wrapper_so_the_box_is_not_the_hit(page, s):
    await page.set_content(s["html"])
    hit = await _hit_at(page, None, await _point(page, s))
    box = await pointed_target(page, None, await page.locator(s["box"]).evaluate(ED_JS), True, None)

    assert await _same(page, hit, await page.locator(s["hit"]).element_handle())
    assert not await _same(page, hit, await page.locator(s["target"]).element_handle())
    assert await box_is_hit(box, hit) is False


@shape
async def test_box_kept_ships_a_locator_that_is_not_the_target(page, s):
    """The defect: with STEP A's box kept, the read's locator is not the element it reads."""
    await page.set_content(s["html"])
    result = await _box_call(page, s)

    assert result["found"] is True  # it ships something, and it is wrong
    assert not await _resolves_to(page, result["best_locator"], s["target"])
    if s["box"] == "section#root":
        # live: shipped #root, the section that contains the count but is not the count
        assert await _resolves_to(page, result["best_locator"], s["box"])


@shape
async def test_box_dropped_ships_the_target_itself(page, s):
    """The fix: no box, the call goes on from the agent's point and ships the element it reads."""
    await page.set_content(s["html"])
    x, y = (int(v) for v in await _point(page, s))
    result = await _read_call(page, s, x=x, y=y, element_data=None, vision_point=(x, y))

    assert result["found"] is True
    assert await _resolves_to(page, result["best_locator"], s["target"])


async def test_a_box_that_is_the_hit_passes_the_rule(page):
    await page.set_content('<input id="name" value="Alice"><p id="label">Name</p>')
    name = page.locator("#name")
    bb = await name.bounding_box()
    hit = await _hit_at(page, None, (bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2))
    box = await pointed_target(page, None, await name.evaluate(ED_JS), True, None)

    assert await _same(page, hit, await name.element_handle())
    assert await box_is_hit(box, hit) is True
    assert await box_is_hit(await page.locator("#label").element_handle(), hit) is False


async def test_a_read_naming_no_element_and_no_text_is_refused(page):
    await page.set_content(TODOMVC)
    result = await find_unique_locator_action(
        x=1000,
        y=300,
        element_id="elem_3",
        element_description="the item count",
        expected_text=None,
        candidate_locator=".todo-count",
        element_data=None,
        action="get_text",
        locate_only=False,
        page=page,
    )

    assert result["found"] is False
    assert result["error_type"] == "NoElementEvidence"
