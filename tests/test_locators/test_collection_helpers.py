"""Unit tests for the pure/deterministic collection helpers.

Covers the classification and selector-derivation logic in
browser_service.locators.handlers.collection that runs before any live
page work: _extract_collection_class and the tag / class strategies of
_find_collection_locator (driven by a counting page stub, no browser).
The finder as a whole: test_find_group_live.py.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from browser_service.locators.handlers.collection import (
    _extract_collection_class,
    _find_collection_by_text_traversal,
    _find_collection_locator,
)


class _CountPage:
    """A page stub whose locator(sel).count() returns a per-selector count."""

    def __init__(self, counts: dict):
        self._counts = counts

    def locator(self, selector):
        m = MagicMock()
        m.count = AsyncMock(return_value=self._counts.get(selector, 0))
        return m


class TestExtractCollectionClass:
    def test_semantic_pattern_class_wins(self):
        assert _extract_collection_class({"className": "product-row highlighted"}) == "product-row"

    def test_empty_class_returns_none(self):
        assert _extract_collection_class({"className": ""}) is None

    def test_utility_only_classes_return_none(self):
        # short + letter-number + single-letter-hyphen utilities are all skipped
        assert _extract_collection_class({"className": "mt-4 px-12 d-flex p-2"}) is None

    def test_meaningful_component_class_is_returned(self):
        # long, non-utility, no collection keyword → component-like, returned
        assert _extract_collection_class({"className": "productContainer"}) == "productContainer"


class TestFindCollectionLocator:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "counts, tag, cls, address",
        [
            ({"tbody tr": 5, ".row": 9}, "tr", "row", "tbody tr"),
            ({"table tr:not(:first-child)": 4}, "tr", "row", "table tr:not(:first-child)"),
            ({"ul li": 3}, "li", "item", "ul li"),
            ({"ol li": 3}, "li", "item", "ol li"),
            ({".product-row": 8}, "div", "product-row", ".product-row"),
            ({".product-row": 1}, "div", "product-row", None),
            ({"tbody tr": 5}, "tr", "", None),  # a row without a class: the walk finds it
        ],
    )
    async def test_the_kind_of_the_pointed_element(self, counts, tag, cls, address):
        data = {"tagName": tag, "className": cls}
        found = await _find_collection_locator(_CountPage(counts), data)
        assert (found and found["locator"]) == address
        assert not found or found["count"] == counts[address]


class _TravLocator:
    def __init__(self, count, row_info=None):
        self._count = count
        self._row_info = row_info

    @property
    def first(self):
        return self

    async def count(self):
        return self._count

    async def evaluate(self, _js):
        return self._row_info


class _TraversalPage:
    """page.locator(text=…) is the beacon; any other selector is the validation query."""

    def __init__(self, beacon_count, row_info, validate_count):
        self._beacon = beacon_count
        self._row_info = row_info
        self._validate = validate_count

    def locator(self, selector):
        if selector.startswith("text="):
            return _TravLocator(self._beacon, self._row_info)
        return _TravLocator(self._validate)


class TestFindCollectionByTextTraversal:
    @pytest.mark.asyncio
    async def test_class_anchored_locator_built_and_validated(self):
        row_info = {
            "tag": "tr",
            "className": "product-row",
            "parentAnchor": "tbody",
            "role": "",
            "siblingCount": 5,
        }
        page = _TraversalPage(beacon_count=1, row_info=row_info, validate_count=5)
        result = await _find_collection_by_text_traversal(page, "Cierra")
        assert result["locator"] == "tbody > tr.product-row"
        assert result["count"] == 5
        assert result["row_class"] == "product-row"

    @pytest.mark.asyncio
    async def test_bare_tr_without_class_or_anchor(self):
        row_info = {"tag": "tr", "className": "", "parentAnchor": "", "role": "", "siblingCount": 4}
        page = _TraversalPage(beacon_count=1, row_info=row_info, validate_count=4)
        result = await _find_collection_by_text_traversal(page, "Cierra")
        assert result["locator"] == "tbody tr"

    @pytest.mark.asyncio
    async def test_role_row_without_class(self):
        row_info = {
            "tag": "div",
            "className": "",
            "parentAnchor": "",
            "role": "row",
            "siblingCount": 6,
        }
        page = _TraversalPage(beacon_count=1, row_info=row_info, validate_count=6)
        result = await _find_collection_by_text_traversal(page, "Cierra")
        assert result["locator"] == '[role="row"]'

    @pytest.mark.asyncio
    async def test_beacon_not_found_returns_none(self):
        page = _TraversalPage(beacon_count=0, row_info=None, validate_count=0)
        assert await _find_collection_by_text_traversal(page, "Nobody") is None

    @pytest.mark.asyncio
    async def test_short_text_is_skipped(self):
        assert await _find_collection_by_text_traversal(_TraversalPage(1, {}, 1), "a") is None
