"""Which list or table a step speaks of (``locators/group_scope.py``): the one, or more than one. No browser."""

import pytest

from browser_service.locators.group_scope import names_one_box


@pytest.mark.parametrize(
    "words",
    [
        "all rows of the results table",
        "every row of the table",
        "each item in the list",
        "all items of the list",
        # as real plans say it
        "all active data rows in the web table (excluding empty rows)",
        "the title links of all books in the main product grid on the page",
        "the list of all books in the main product grid on the first page",
        "all rows of Table 1 (labeled 'Example 1')",
        "all items in results list",
        "all table data rows in the web table",
        "all non-empty table data rows in the main web table grid",
        "table rows in the web tables grid",
        "the visible rows inside the table grid in the main content area",
        "the cell in the first row and second column of the first table (Table 1)",
    ],
)
def test_one(words):
    assert names_one_box(words)


@pytest.mark.parametrize(
    "words",
    [
        "all rows from every table",
        "all items from each list",
        "the rows of each results table",
        "the rows of either table",
        "all rows per table",
        "all rows from any table",
        "all items of the list in all cards",
        "all rows of both tables",
        "the rows of the tables",
        "all items in all lists",
        "all rows of every table in the grid",
        "all rows of all tables in the grid",
        "all rows of the first table and every other table",
        "all rows of the first table and the second table",
        "all rows of the table in each section",
        "all items of the list on every card",
        "every table row on the page",
        "all links on the page",
        "",
    ],
)
def test_more_than_one_or_none(words):
    assert not names_one_box(words)
