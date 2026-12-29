"""One call of the finder on a page of real Chromium: what it ships, and whether that is the element meant."""

from playwright.async_api import async_playwright

from browser_service.agent.actions import find_unique_locator_action
from browser_service.locators.click_target import ELEMENT_DATA_JS

POINT, NUMBER = "point", "number"


async def ship(html, at, words=None, action="click", by=NUMBER, description="the one", **more):
    """The finder's result for a call that points at the element ``at``, and whether it is that element
    (for a wait: that element or one inside it)."""
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        try:
            page = await browser.new_page(viewport={"width": 1280, "height": 900})
            await page.set_content(html)
            box = await page.locator(at).bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            result = await find_unique_locator_action(
                x=x,
                y=y,
                element_id="elem_1",
                element_description=description,
                expected_text=words,
                element_data=await page.locator(at).evaluate(ELEMENT_DATA_JS)
                if by == NUMBER
                else None,
                page=page,
                is_collection=False,
                group_mark=False,
                action=action,
                vision_point=(x, y),
                agent_point=(x, y),
                pointed_by_index=by == NUMBER,
                step_description=description,
                **more,
            )
            if not result.get("found"):
                return result, False
            element = await page.locator(at).element_handle()
            return result, await page.locator(result["best_locator"]).evaluate(
                "(e, t) => e === t || t.contains(e)", element
            )
        finally:
            await browser.close()
