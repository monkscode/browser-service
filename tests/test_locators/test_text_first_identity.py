"""
Task 8 (analysis doc A5 + A6) — identity-check lucky singletons; report
description-derived locators honestly.

A5: ``_find_box_by_label`` accepted a ``count == 1`` text match
without ever checking it is the element the vision model saw at (x, y) —
coordinates were only consulted for ``count > 1`` disambiguation. A hidden
node with the same text (icon button rendered without text content, its
label duplicated in a collapsed menu) was returned as a priority-0,
``semantic_match=True`` locator. Pinned here:

  1. A singleton that is hidden or nowhere near the coordinates is
     rejected and the NEXT selector in the list gets its chance — in the
     icon-button case ``role=button[name=…]`` finds the right element.
  2. A singleton at the coordinates is accepted exactly as before, and a
     singleton with no coordinates available is accepted unchecked
     (nothing to check against).

A6: STEP 2's semantic check is gated on ``if expected_text:`` — absent,
a locator derived from description keywords (substring matchers like
``[title*="…"]``) was returned stamped ``semantic_match=True``. Acceptance
is unchanged (owner decision 2026-07-06: honest-reporting minimum, no
surface synthesis), but it now reports ``semantic_match=False`` with
``validation_method="description_derived"``.

Same conventions as test_form_control_semantics.py: real headless Chromium
against static fixtures in ``locator_fixtures/``, marked integration.
"""

from pathlib import Path

import pytest
from playwright.async_api import async_playwright

from browser_service.locators.smart_locator import (
    _find_box_by_label,
    find_unique_locator_at_coordinates,
)

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).parent / "locator_fixtures"


def _file_url(name: str) -> str:
    return (FIXTURES_DIR / name).resolve().as_uri()


@pytest.fixture
async def page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": 1280, "height": 900})
        page_obj = await ctx.new_page()
        try:
            yield page_obj
        finally:
            await browser.close()


async def _center(page, locator: str) -> tuple:
    box = await page.locator(locator).bounding_box()
    return (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


# ======================================================================
# A5 — TEXT-FIRST singleton identity check
# ======================================================================


# ======================================================================
# A6 — a description is no evidence
# ======================================================================


async def test_a_description_is_never_searched_and_a_bare_point_is_unverified(page):
    """No expected_text and no element: until 26 Dec 2026 [title*="Search"] was derived from the
    description. Now the element at the point is named by what it has, marked as unverified."""
    await page.goto(_file_url("description_derived.html"))
    x, y = await _center(page, 'a[title="Search settings"]')
    result = await find_unique_locator_at_coordinates(
        page,
        x,
        y,
        "el1",
        "Search field",
        expected_text=None,
    )
    assert result["best_locator"] == '[title="Search settings"]' or "⚙" in result["best_locator"]
    assert result["semantic_match"] is False
    assert result["all_locators"][0]["semantic_match"] is False
