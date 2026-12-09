"""The cascade's skip mode for STEP 0 (NLRF weekly d23, jQuery UI autocomplete).

STEP 0 shipped ``#ui-id-6`` (a session counter, volatile) for the suggestion "India", because no
stable element-data candidate validated. actions.py then runs the cascade once more with
``skip_element_data_step=True``: STEP 0 must not run again, and a collection word in the
description ("the list of suggestions") must not skip STEP 1 — STEP 0 just proved the pointed
element is ONE unique node, so the text search is the step that can find ``text="India"``.

Same mocking as test_collection_cardinality.py (no browser).
"""

from unittest.mock import AsyncMock, MagicMock, patch

from browser_service.locators import smart_locator

DESCRIPTION = "India in the list of suggestions"
ELEMENT_DATA = {"tagName": "li", "id": "ui-id-6", "textContent": "India"}


async def _run(**kwargs):
    with (
        patch.object(
            smart_locator, "_generate_locators_from_element_data", AsyncMock(return_value=None)
        ) as step0,
        patch.object(
            smart_locator, "_find_collection_by_text_traversal", AsyncMock(return_value=None)
        ) as collection,
        patch.object(
            smart_locator, "_find_element_by_expected_text", AsyncMock(return_value=None)
        ) as text_first,
        patch.object(smart_locator, "_find_element_by_description", AsyncMock(return_value=None)),
        patch.object(
            smart_locator, "_find_element_via_accessibility", AsyncMock(return_value=None)
        ),
    ):
        page = MagicMock()
        page.evaluate = AsyncMock(return_value=None)
        await smart_locator.find_unique_locator_at_coordinates(
            page=page,
            x=100,
            y=200,
            element_id="elem_1",
            element_description=DESCRIPTION,
            expected_text="India",
            element_data=ELEMENT_DATA,
            search_context=page,
            **kwargs,
        )
        return step0, collection, text_first


async def test_skip_mode_does_not_run_step0():
    step0, _, _ = await _run(skip_element_data_step=True)
    step0.assert_not_awaited()


async def test_skip_mode_runs_text_first_despite_a_collection_word():
    _, collection, text_first = await _run(skip_element_data_step=True)
    collection.assert_not_awaited()
    text_first.assert_awaited_once()


async def test_control_default_runs_step0_and_the_collection_word_skips_text_first():
    """Control: without the flag, today's path — STEP 0 runs, the keyword collection skips STEP 1."""
    step0, collection, text_first = await _run()
    step0.assert_awaited_once()
    collection.assert_awaited_once()
    text_first.assert_not_awaited()
