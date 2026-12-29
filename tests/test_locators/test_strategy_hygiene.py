"""
Unit tests for the E5 strategy-hygiene batch (analysis doc C2-C6).

Covers the extracted seams in browser_service.locators.smart_locator:
  - _build_element_data_candidates(): C3 (emit the test attribute that
    actually exists on the element)
C2, C4, C5 and C6 (the forms, the quoting and the words of the coordinate strategies) are in
test_pointed_address_live.py.

Each sub-item's tests were written against the buggy behavior first and
watched fail before the fix landed.
"""

from browser_service.locators.smart_locator import (
    PRIORITY_TEST_ID,
    _build_element_data_candidates,
)


class TestElementDataTestAttribute:
    """C3: STEP 0 must emit the test attribute that actually exists.

    _extract_dom_node_attributes coalesces data-testid/data-test into one
    dataTestId field. The old emitter always built [data-testid=...], so an
    element carrying only data-test produced a selector matching 0 elements
    and the best available hook was silently lost.
    """

    def test_data_test_source_emits_data_test_selector(self):
        candidates = _build_element_data_candidates(
            {"dataTestId": "login-btn", "dataTestAttr": "data-test"}
        )
        test_candidates = [c for c in candidates if c["priority"] == PRIORITY_TEST_ID]
        assert len(test_candidates) == 1
        assert test_candidates[0]["locator"] == '[data-test="login-btn"]'
        assert test_candidates[0]["type"] == "data-test"

    def test_data_testid_source_emits_data_testid_selector(self):
        candidates = _build_element_data_candidates(
            {"dataTestId": "login-btn", "dataTestAttr": "data-testid"}
        )
        test_candidates = [c for c in candidates if c["priority"] == PRIORITY_TEST_ID]
        assert test_candidates[0]["locator"] == '[data-testid="login-btn"]'
        assert test_candidates[0]["type"] == "data-testid"

    def test_missing_source_attr_defaults_to_data_testid(self):
        """element_data built by older/other paths has no dataTestAttr key."""
        candidates = _build_element_data_candidates({"dataTestId": "login-btn"})
        test_candidates = [c for c in candidates if c["priority"] == PRIORITY_TEST_ID]
        assert test_candidates[0]["locator"] == '[data-testid="login-btn"]'

    def test_no_test_attr_no_candidate(self):
        candidates = _build_element_data_candidates({"id": "x"})
        assert [c for c in candidates if c["priority"] == PRIORITY_TEST_ID] == []


class TestParentContextCssStep0:
    """The Priority-5.5 parent-context CSS fallback must fire for the STEP-0
    payload. ``_extract_dom_node_attributes`` — the only producer that reaches
    ``_build_element_data_candidates`` — carries the parent's classes as
    ``parentClassName`` and emits no ``parentId``/``parentClass``. The block
    read only ``parentClass``, so it was dead for every STEP-0 element that
    lacked an id/name of its own.
    """

    def test_parent_class_css_from_step0_parent_class_name(self):
        candidates = _build_element_data_candidates(
            {
                "tagName": "input",
                "type": "text",
                "id": "",
                "name": "",
                "parentClassName": "search-box wrapper",
            }
        )
        parent_css = [c for c in candidates if c["type"] == "parent-class-css"]
        assert len(parent_css) == 1
        assert parent_css[0]["locator"] == '.search-box input[type="text"]'

    def test_legacy_parent_class_key_still_read(self):
        """Coordinate-shape payloads carry ``parentClass`` — keep them working."""
        candidates = _build_element_data_candidates(
            {
                "tagName": "input",
                "id": "",
                "name": "",
                "parentClass": "legacy-wrap",
            }
        )
        parent_css = [c for c in candidates if c["type"] == "parent-class-css"]
        assert len(parent_css) == 1
        assert parent_css[0]["locator"] == ".legacy-wrap input"

    def test_no_parent_context_no_candidate(self):
        candidates = _build_element_data_candidates(
            {
                "tagName": "input",
                "id": "",
                "name": "",
            }
        )
        assert [c for c in candidates if c["type"] == "parent-class-css"] == []


class FakeLocator:
    """Stands in for a Playwright Locator: count() plus the element-info
    evaluate() that validate_semantic_match's fallback path runs."""

    def __init__(self, count: int, text: str = ""):
        self._count = count
        self._text = text

    async def count(self) -> int:
        return self._count

    async def evaluate(self, js: str) -> dict:
        return {
            "textContent": self._text,
            "textContentLength": len(self._text),
            "innerText": self._text,
            "placeholder": "",
            "ariaLabel": "",
            "value": "",
        }


class FakeSearchContext:
    """Maps selector string -> FakeLocator, like page.locator(sel)."""

    def __init__(self, locators: dict):
        self._locators = locators

    def locator(self, selector: str) -> FakeLocator:
        return self._locators[selector]


def make_strategy_pair() -> list:
    """A priority-1 id candidate plus a priority-6 text candidate, both of
    which the fake DOM will report as unique."""
    return [
        {"type": "id", "locator": "id=save", "priority": 1, "strategy": "Native ID attribute"},
        {
            "type": "text",
            "locator": 'text="Submit order"',
            "priority": 6,
            "strategy": "Visible text content",
        },
    ]
