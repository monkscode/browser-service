"""
Unit tests for browser_service.locators.smart_locator.

Tests deterministic helper functions that have no Playwright dependency:
  - is_dropdown_element()
  - Priority constants are ordered correctly
"""

import pytest

from browser_service.locators.smart_locator import (
    DROPDOWN_CSS_PATTERNS,
    DROPDOWN_KEYWORDS,
    PRIORITY_ARIA_LABEL,
    PRIORITY_CSS_CLASS,
    PRIORITY_ID,
    PRIORITY_NAME,
    PRIORITY_TEST_ID,
    _names_a_group,
    is_dropdown_element,
)


class TestIsDropdownElement:
    """Tests for is_dropdown_element()."""

    # --- Description-based detection ---

    def test_description_dropdown_keyword(self):
        assert is_dropdown_element({}, "Select a country dropdown") is True

    def test_description_select_keyword(self):
        assert is_dropdown_element({}, "Select payment method") is True

    def test_description_combobox_keyword(self):
        assert is_dropdown_element({}, "Open the combobox for cities") is True

    def test_description_picker_keyword(self):
        assert is_dropdown_element({}, "Date picker field") is True

    def test_description_no_dropdown_keyword(self):
        """A description with no dropdown keyword must classify as False.

        `isinstance(result, bool)` passed for True as well, so the negative case
        — the one that stops non-dropdowns entering the dropdown handler — was
        never actually checked.
        """
        assert is_dropdown_element({}, "Click the submit button") is False

    # --- ARIA role detection ---

    def test_combobox_role(self):
        assert is_dropdown_element({"role": "combobox"}) is True

    def test_listbox_role(self):
        assert is_dropdown_element({"role": "listbox"}) is True

    def test_button_role_not_dropdown(self):
        result = is_dropdown_element({"role": "button"})
        assert result is False

    def test_role_case_insensitive(self):
        assert is_dropdown_element({"role": "COMBOBOX"}) is True

    # --- Native select tag ---

    def test_select_tag_is_dropdown(self):
        assert is_dropdown_element({"tagName": "select"}) is True

    def test_input_tag_not_dropdown(self):
        result = is_dropdown_element({"tagName": "input"})
        assert result is False

    # --- CSS class patterns ---

    def test_kendo_multiselect_class(self):
        assert is_dropdown_element({"className": "k-multiselect some-class"}) is True

    def test_kendo_dropdown_class(self):
        assert is_dropdown_element({"className": "k-dropdown"}) is True

    def test_material_ui_select_class(self):
        assert is_dropdown_element({"className": "MuiSelect-root"}) is True

    def test_react_select_class(self):
        assert is_dropdown_element({"className": "react-select__control"}) is True

    def test_generic_button_class_not_dropdown(self):
        result = is_dropdown_element({"className": "btn btn-primary"})
        assert result is False

    # --- Empty / None element_data ---

    def test_none_element_data_with_description(self):
        assert is_dropdown_element(None, "Select from dropdown") is True

    def test_none_element_data_no_description(self):
        result = is_dropdown_element(None)
        assert result is False

    def test_empty_dict_no_description(self):
        result = is_dropdown_element({})
        assert result is False


class TestPriorityOrdering:
    """Priority constants must be ordered correctly (lower = higher priority)."""

    def test_id_beats_test_id(self):
        assert PRIORITY_ID < PRIORITY_TEST_ID

    def test_test_id_beats_name(self):
        assert PRIORITY_TEST_ID < PRIORITY_NAME

    def test_name_beats_aria_label(self):
        assert PRIORITY_NAME < PRIORITY_ARIA_LABEL


class TestDropdownConstants:
    """Verify DROPDOWN_KEYWORDS and DROPDOWN_CSS_PATTERNS are well-formed."""

    def test_dropdown_keywords_not_empty(self):
        assert len(DROPDOWN_KEYWORDS) > 0

    def test_dropdown_keywords_all_lowercase(self):
        for kw in DROPDOWN_KEYWORDS:
            assert kw == kw.lower(), f"Keyword '{kw}' should be lowercase"

    def test_dropdown_keywords_contains_select(self):
        assert "select" in DROPDOWN_KEYWORDS

    def test_dropdown_keywords_contains_combobox(self):
        assert "combobox" in DROPDOWN_KEYWORDS

    def test_dropdown_css_patterns_not_empty(self):
        assert len(DROPDOWN_CSS_PATTERNS) > 0

    def test_dropdown_css_patterns_are_strings(self):
        for pattern in DROPDOWN_CSS_PATTERNS:
            assert isinstance(pattern, str)


class TestNamesAGroup:
    """The words of a description that mean several elements."""

    @pytest.mark.parametrize("description", ["all visible rows", "list of items", "each price"])
    def test_group_words(self, description):
        assert _names_a_group(description) is True

    @pytest.mark.parametrize("description", ["submit button", "menu entry", "product card"])
    def test_one_element(self, description):
        assert _names_a_group(description) is False


class TestDropdownOverridesCollection:
    """Bug 3 guard: is_dropdown_element is what find_group asks before a class counts as a group
    (test_find_group_live.py)."""

    def test_the_row_around_a_tom_select_is_a_dropdown(self):
        """
        Pre-fix Tom Select scenario — element_data carries 'form-group row'
        because browser-use coords landed on the outer Bootstrap row: the
        description contains 'dropdown'.
        """
        element_data = {"tagName": "div", "className": "form-group row"}
        description = "Rate Group dropdown"
        assert is_dropdown_element(element_data, description) is True

    def test_tom_select_wrapper_with_ts_class_is_dropdown(self):
        """When the wrapper class itself is .ts-wrapper, dropdown still wins."""
        element_data = {"tagName": "div", "className": "ts-wrapper"}
        description = "Country dropdown"
        assert is_dropdown_element(element_data, description) is True

    def test_a_table_row_is_no_dropdown(self):
        """Negative control: a real table row has no dropdown signals."""
        element_data = {"tagName": "tr", "className": "data-row"}
        description = "first data row"
        assert is_dropdown_element(element_data, description) is False

    def test_combobox_role_overrides_collection_class(self):
        """role=combobox is a high-confidence dropdown signal even on a div with collection-like classes."""
        element_data = {"tagName": "div", "className": "row form-group", "role": "combobox"}
        description = "country selector"
        assert is_dropdown_element(element_data, description) is True
