"""
Unit tests for the Day 02 validate_semantic_match rewrite.

Covers:
  - Fast-path rejection: candidate locator is unique but resolves to the wrong element
  - Bare input (empty expected_text): new function does NOT silently return True when
    haystack is non-empty (old short-circuit removed)
  - Icon/aria-only match: the aria-label matches expected_text → True

These tests exercise validate_semantic_match directly (unit) and the Change C
fast-path integration via find_unique_locator_action (integration/mocked).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _make_page_with_evaluate(evaluate_result):
    """Build a mock Playwright page whose locator().evaluate() returns evaluate_result."""
    locator_mock = AsyncMock()
    locator_mock.count = AsyncMock(return_value=1)
    locator_mock.evaluate = AsyncMock(return_value=evaluate_result)

    page = MagicMock()
    page.locator = MagicMock(return_value=locator_mock)
    return page


def _showing(text="", aria_label=""):
    """A page whose one element shows the text and carries the aria-label."""
    return _make_page_with_evaluate(
        {"textContent": text, "innerText": text, "ariaLabel": aria_label}
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test: no `if not expected_text: return True` short-circuit
# ─────────────────────────────────────────────────────────────────────────────


class TestEmptyExpectedText:
    """Bare-input case: expected_text is absent. Old code silently returned True."""

    @pytest.mark.asyncio
    async def test_empty_expected_text_non_empty_haystack_does_not_return_true(self):
        """
        When expected_text is '' and the element shows a text, the function
        must NOT return (True, '').
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _showing("Enter your login email")
        is_match, observed = await validate_semantic_match("", page=page, locator="#e")

        # Old behaviour was (True, "") — new behaviour must be different.
        assert not is_match, (
            "Expected (False, ...) when expected_text is empty but haystack "
            "is non-empty — the old short-circuit has been removed."
        )

    @pytest.mark.asyncio
    async def test_empty_expected_text_empty_haystack_is_accepted(self):
        """
        Truly anonymous element: empty expected_text AND empty haystack.
        The function should accept it (the only case the old short-circuit protected).
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        is_match, _ = await validate_semantic_match("", page=_showing(), locator="#e")
        assert is_match, (
            "Anonymous element (empty haystack) with empty expected_text should be accepted"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Test: icon / aria-only buttons (probe 16 case)
# ─────────────────────────────────────────────────────────────────────────────


class TestIconAriaOnlyButton:
    """The aria-label is the sole semantic surface — probe 16 icon case."""

    @pytest.mark.asyncio
    async def test_ax_name_matches_expected_text(self):
        """
        Icon-only submit button: aria-label 'Submit the form'.
        expected_text='Submit the form' → should match.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _showing(aria_label="Submit the form")
        is_match, _ = await validate_semantic_match("Submit the form", page=page, locator="#e")
        assert is_match

    @pytest.mark.asyncio
    async def test_ax_name_does_not_match_wrong_sibling(self):
        """
        Wrong sibling: aria-label 'Log in'.
        expected_text='Register' → should not match.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _showing(aria_label="Log in")
        is_match, _ = await validate_semantic_match("Register", page=page, locator="#e")
        assert not is_match


# ─────────────────────────────────────────────────────────────────────────────
# Test: the element is read on the page
# ─────────────────────────────────────────────────────────────────────────────


class TestReadOnThePage:
    """One page.locator(sel).evaluate() call. Verifies the rejection scenario from probe 06."""

    @pytest.mark.asyncio
    async def test_wrong_element_via_evaluate_returns_false(self):
        """
        Probe 06 scenario: #search-input resolves to placeholder 'Search the site',
        but expected_text is 'Search products'.
        Legacy path should return False — the hole is closed.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _make_page_with_evaluate(
            {
                "tag": "input",
                "textContent": "",
                "innerText": "",
                "placeholder": "Search the site",
                "ariaLabel": "",
                "value": "",
            }
        )

        is_match, observed = await validate_semantic_match(
            "Search products", page=page, locator="#search-input"
        )
        assert not is_match
        assert "search the site" in observed.lower() or observed == ""

    @pytest.mark.asyncio
    async def test_correct_element_via_evaluate_returns_true(self):
        """
        Same probe 06 page: #product-search has placeholder 'Search products'.
        expected_text='Search products' → should match.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _make_page_with_evaluate(
            {
                "tag": "input",
                "textContent": "",
                "innerText": "",
                "placeholder": "Search products",
                "ariaLabel": "",
                "value": "",
            }
        )

        is_match, _ = await validate_semantic_match(
            "Search products", page=page, locator="#product-search"
        )
        assert is_match


# ─────────────────────────────────────────────────────────────────────────────
# Test: Change C fast-path integration — semantic mismatch falls through
# ─────────────────────────────────────────────────────────────────────────────


class TestChangeCFastPath:
    """
    Verify that the actions.py count==1 path now calls validate_semantic_match
    before returning, and falls through to the smart-locator path on mismatch.
    """

    @pytest.mark.asyncio
    async def test_semantic_mismatch_falls_through_to_smart_locator(self):
        """
        Probe 06: candidate '#search-input' is unique (count==1) but resolves to the
        wrong element.  With Change C, the fast-path must NOT return it; instead it
        falls through to find_unique_locator_at_coordinates.
        After fallthrough, smart_locator returns found=False (no real browser),
        but the candidate locator must NOT appear as best_locator.
        """
        from browser_service.agent.actions import find_unique_locator_action

        # Mock page: count=1 (unique), evaluate returns the WRONG element's text
        locator_mock = AsyncMock()
        locator_mock.count = AsyncMock(return_value=1)
        locator_mock.evaluate = AsyncMock(
            return_value={
                "tag": "input",
                "textContent": "",
                "innerText": "",
                "placeholder": "Search the site",  # wrong element
                "ariaLabel": "",
                "value": "",
            }
        )

        page = MagicMock()
        page.url = "https://example.com"
        page.locator = MagicMock(return_value=locator_mock)

        # Patch find_unique_locator_at_coordinates where actions.py imports it from.
        # actions.py does: from browser_service.locators import find_unique_locator_at_coordinates
        with patch(
            "browser_service.locators.find_unique_locator_at_coordinates",
            new=AsyncMock(
                return_value={
                    "found": False,
                    "element_id": "elem_1",
                    "description": "search input",
                    "error": "Semantic mismatch in test",
                }
            ),
        ):
            result = await find_unique_locator_action(
                x=100,
                y=200,
                element_id="elem_1",
                element_description="search products input",
                expected_text="Search products",
                candidate_locator="#search-input",
                page=page,
            )

        # The wrong candidate must NOT be the best_locator
        assert result.get("best_locator") != "#search-input", (
            "The semantically-wrong candidate '#search-input' must not be returned "
            "as best_locator after Change C closes the fast-path hole."
        )

    @pytest.mark.asyncio
    async def test_no_expected_text_no_element_data_refuses_unique_candidate(self):
        """
        bs #72: a unique candidate with no expected_text AND no element_data is no
        evidence at all — it is refused, not accepted on its count, and the page is
        never touched.
        """
        from browser_service.agent.actions import find_unique_locator_action

        locator_mock = AsyncMock()
        locator_mock.count = AsyncMock(return_value=1)

        page = MagicMock()
        page.url = "https://example.com"
        page.locator = MagicMock(return_value=locator_mock)

        result = await find_unique_locator_action(
            x=100,
            y=200,
            element_id="elem_1",
            element_description="some button",
            expected_text=None,
            candidate_locator="#submit-btn",
            page=page,
        )

        assert result.get("found") is False
        assert result.get("error_type") == "NoElementEvidence"
        assert result.get("best_locator") is None
        page.locator.assert_not_called()

    @pytest.mark.asyncio
    async def test_semantic_match_returns_candidate_directly(self):
        """
        When the candidate resolves to the correct element (semantic match),
        the fast-path returns it without falling through.
        """
        from browser_service.agent.actions import find_unique_locator_action

        locator_mock = AsyncMock()
        locator_mock.count = AsyncMock(return_value=1)
        locator_mock.evaluate = AsyncMock(
            return_value={
                "tag": "input",
                "textContent": "",
                "innerText": "",
                "placeholder": "Search products",
                "ariaLabel": "",
                "value": "",
            }
        )

        page = MagicMock()
        page.url = "https://example.com"
        page.locator = MagicMock(return_value=locator_mock)

        result = await find_unique_locator_action(
            x=100,
            y=200,
            element_id="elem_1",
            element_description="product search input",
            expected_text="Search products",
            candidate_locator="#product-search",
            page=page,
        )

        assert result.get("found") is True
        assert result.get("best_locator") == "#product-search"


# ─────────────────────────────────────────────────────────────────────────────
# Test: word-level soft match — per-field, not combined haystack
# ─────────────────────────────────────────────────────────────────────────────


class TestWordLevelSoftMatch:
    """
    Verifies that word-level matching requires all significant words to appear
    in the same individual field, not scattered across different fields.
    """

    @pytest.mark.asyncio
    async def test_words_in_same_field_match(self):
        """
        "email login" reversed against "Please enter your login email": not a
        substring, but both words are in the meaningful field → True.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _showing("Please enter your login email")
        is_match, _ = await validate_semantic_match("email login", page=page, locator="#e")
        assert is_match

    @pytest.mark.asyncio
    async def test_words_split_across_fields_rejected(self):
        """
        "delete" in meaningful, "row" in aria-label.
        expected="delete row": no single field contains both words → False.
        Old combined-haystack code would have matched this incorrectly.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _showing("delete account", aria_label="row 5")
        is_match, _ = await validate_semantic_match("delete row", page=page, locator="#e")
        assert not is_match

    @pytest.mark.asyncio
    async def test_partial_words_rejected(self):
        """
        Only one of the required words appears in any field → False.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _showing("Delete this item")
        is_match, _ = await validate_semantic_match("delete row", page=page, locator="#e")
        assert not is_match

    @pytest.mark.asyncio
    async def test_two_char_words_included(self):
        """
        "so do" — both words are exactly 2 chars, kept by the >= 2 filter.
        "so do" is not a substring of "I do so agree" (reversed order fails exact check),
        but word-level match finds both "so" and "do" present in the field → True.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _showing("I do so agree")
        is_match, _ = await validate_semantic_match("so do", page=page, locator="#e")
        assert is_match


# ─────────────────────────────────────────────────────────────────────────────
# Test: container rejection
# ─────────────────────────────────────────────────────────────────────────────


class TestContainerRejection:
    """
    Verifies that elements whose text surface far exceeds the search term are
    rejected as layout containers, even when the expected text is present.
    """

    @pytest.mark.asyncio
    async def test_legacy_path_textcontentlength_triggers_rejection(self):
        """
        Legacy path: textContent is short (contains "Submit") but textContentLength=800
        reveals the full DOM length. Container check fires on 800 > 500 → rejected.
        Without textContentLength the substring match would return True — this test
        confirms it is textContentLength, not the sliced textContent, doing the work.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _make_page_with_evaluate(
            {
                "tag": "div",
                "textContent": "Submit",  # sliced view contains expected text
                "textContentLength": 800,  # full length reveals container
                "innerText": "",
                "placeholder": "",
                "ariaLabel": "",
                "value": "",
            }
        )

        is_match, _ = await validate_semantic_match("Submit", page=page, locator="div.content")
        assert not is_match

    @pytest.mark.asyncio
    async def test_legacy_path_without_textcontentlength_not_rejected(self):
        """
        Legacy path: no textContentLength key in evaluate result (e.g. old mock or
        element where JS returns partial data). Fallback uses len(textContent) which
        is ≤ 500. Threshold is ≥ 500, so container check never fires. Substring
        match proceeds normally → True.
        This is the backward-compat guarantee: missing the field is safe, not broken.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _make_page_with_evaluate(
            {
                "tag": "input",
                "textContent": "",
                "innerText": "",
                "placeholder": "Submit",
                "ariaLabel": "",
                "value": "",
                # no textContentLength key
            }
        )

        is_match, _ = await validate_semantic_match("Submit", page=page, locator="#submit-btn")
        assert is_match

    @pytest.mark.asyncio
    async def test_legacy_path_normal_size_accepted(self):
        """
        Legacy path: textContentLength=100. 100 > 500 = False.
        Substring match on textContent succeeds → True.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _make_page_with_evaluate(
            {
                "tag": "button",
                "textContent": "Submit products",
                "textContentLength": 100,
                "innerText": "Submit products",
                "placeholder": "",
                "ariaLabel": "",
                "value": "",
            }
        )

        is_match, _ = await validate_semantic_match("Submit", page=page, locator="#btn")
        assert is_match

    @pytest.mark.asyncio
    async def test_boundary_at_threshold_not_rejected(self):
        """
        textContentLength=500, expected="Submit" → threshold=max(240,500)=500.
        500 > 500 is False (strict greater-than), so container check does not fire.
        Substring match succeeds → True.
        """
        from browser_service.locators.smart_locator import validate_semantic_match

        page = _make_page_with_evaluate(
            {
                "tag": "div",
                "textContent": "Submit more products",
                "textContentLength": 500,
                "innerText": "Submit more products",
                "placeholder": "",
                "ariaLabel": "",
                "value": "",
            }
        )

        is_match, _ = await validate_semantic_match("Submit", page=page, locator="div.btn")
        assert is_match
