"""
Task D (G4) — date-picker element type: flatpickr detection + widget
metadata so the Assembler can emit the setDate idiom.

Real sites (ASTPP customerReport) render date filters as READONLY
flatpickr inputs (`#customer_cdr_from_date`, class `flatpickr-input`,
`el._flatpickr` instance). `Fill Text` on a readonly input waits for
editability forever — the generated test dies with a timeout at that
step, every run. The only robust path is the widget's own API:
`el._flatpickr.setDate(value, true)` — verified live on the ASTPP site
(2026-07-08), including a date-only value against the site's
'Y-m-d H:i:S' datetime format (flatpickr's parser is lenient).

Pinned here:
  1. Classifier: Tier-0 `flatpickr-input` class rule on inputs;
     "date-picker" vision hint maps; phrase-safe description keywords
     vote (never bare "date" — substring-matches update/validate).
  2. DOM probe: nearest-container date-input scan (mirrors file-upload's
     dedicated scan) — anchors the input from a wrap-mode calendar
     button, rejects containers with no date input, never scans
     body-wide; framework verdict flatpickr vs native.
  3. Handler + STEP-0 dispatch: commits ONLY on flatpickr (native
     input[type=date] falls through to the generic path unchanged);
     payload carries element_type='date-picker', top-level
     datepicker_framework='flatpickr' (the dropdown_framework/select_id
     pipe precedent), element_info.readonly; dropdown_framework must
     NOT leak the flatpickr name.
  4. Plumbing: "date-picker" in the custom action's element_type enum,
     "flatpickr" in framework_hint, system prompt lists in sync
     (including the Task E 'file-upload' gap).
  5. Frames: a date picker inside an iframe is classified without the
     top-document DOM probe (bs #39 item 1); other types still probe.

Integration tests use real headless Chromium against
locator_fixtures/date_picker.html (same conventions as
test_file_upload.py).
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.actions import find_unique_locator_action
from browser_service.locators import convert_to_playwright_locator, dom_probe
from browser_service.locators.classifier import (
    classify_element_type,
    map_vision_hint,
)
from browser_service.locators.frame_locator import strip_frame

FIXTURES_DIR = Path(__file__).parent / "locator_fixtures"
REPO_ROOT = Path(__file__).resolve().parents[2]


# ======================================================================
# Pure classifier tests (no browser)
# ======================================================================


class TestClassifierDatePicker:
    def test_vision_hint_maps(self):
        assert map_vision_hint("date-picker") == "date-picker"

    def test_flatpickr_class_is_tier0(self):
        """ASTPP shape: input.flatpickr-input is HTML-deterministic —
        classified date-picker/flatpickr at high confidence in Tier 0."""
        info = classify_element_type(
            {
                "tagName": "input",
                "type": "text",
                "className": "text field form-control flatpickr-input",
                "id": "customer_cdr_from_date",
            },
            "From Date filter",
        )
        assert info.primary_type == "date-picker"
        assert info.framework == "flatpickr"
        assert info.confidence == "high"
        assert "tier:0" in info.signals

    def test_tier0_input_date_still_wins(self):
        """Existing Tier-0 rule pinned: input[type=date] is native."""
        info = classify_element_type(
            {"tagName": "input", "type": "date", "id": "dob"},
            "date of birth field",
        )
        assert info.primary_type == "date-picker"
        assert info.framework == "native"
        assert info.confidence == "high"

    def test_flatpickr_class_on_non_input_no_tier0(self):
        """The class rule is input-scoped — a div carrying the class
        (calendar overlay chrome) must not classify date-picker in
        Tier 0."""
        info = classify_element_type(
            {"tagName": "div", "className": "flatpickr-input"},
            "some wrapper",
        )
        assert "tier:0" not in info.signals or info.primary_type != "date-picker"

    def test_hint_plus_desc_keyword_votes_high(self):
        info = classify_element_type(
            {"tagName": "button", "className": "calendar-toggle", "type": "button"},
            "calendar button for the from date filter",
            vision_type_hint="date-picker",
        )
        assert info.primary_type == "date-picker"
        assert info.confidence == "high"

    def test_hint_alone_votes_medium(self):
        info = classify_element_type(
            {"tagName": "button", "className": "btn", "type": "button"},
            "the second control in the panel",
            vision_type_hint="date-picker",
        )
        assert info.primary_type == "date-picker"
        assert info.confidence == "medium"

    @pytest.mark.parametrize(
        "desc",
        [
            "from date filter for the CDR report",
            "date picker for the start date",
            "calendar field to choose the end date",
            "due date input on the invoice form",
        ],
    )
    def test_desc_keywords_vote(self, desc):
        info = classify_element_type(
            {"tagName": "input", "type": "text", "className": "form-control"},
            desc,
        )
        assert info.primary_type == "date-picker"

    @pytest.mark.parametrize(
        "desc",
        [
            "update the customer record button",
            "validate the form submit button",
            "candidate name input field",
        ],
    )
    def test_bare_date_substring_does_not_vote(self, desc):
        """'date' hides inside update/validate/candidate — substring
        matching on the bare word would misroute half the app."""
        info = classify_element_type(
            {"tagName": "input", "type": "text", "className": ""},
            desc,
        )
        assert info.primary_type != "date-picker"


# ======================================================================
# Integration: probe + handler + STEP-0 dispatch on a real page
# ======================================================================


@pytest.fixture
async def page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": 1280, "height": 900})
        page_obj = await ctx.new_page()
        await page_obj.goto((FIXTURES_DIR / "date_picker.html").resolve().as_uri())
        try:
            yield page_obj
        finally:
            await browser.close()


async def _center(page, selector: str) -> tuple:
    box = await page.locator(selector).bounding_box()
    assert box, f"{selector} has no bounding box"
    return (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


@pytest.mark.integration
class TestDatePickerProbe:
    async def _probe(self, page, coords):
        from browser_service.locators.dom_probe import probe_specialized_type

        return await probe_specialized_type(
            page=page,
            suspected_type="date-picker",
            coords=coords,
        )

    async def test_flatpickr_input_confirms_itself(self, page):
        coords = await _center(page, "#customer_cdr_from_date")
        result = await self._probe(page, coords)
        assert result["confirmed"] is True
        assert result["framework"] == "flatpickr"
        anchor_id = await page.locator(f"xpath={result['anchor_xpath']}").get_attribute("id")
        assert anchor_id == "customer_cdr_from_date"

    async def test_calendar_button_anchors_sibling_input(self, page):
        """wrap-mode shape: vision clicks the calendar toggle BUTTON —
        the container scan must anchor the id-less sibling input."""
        coords = await _center(page, ".calendar-toggle")
        result = await self._probe(page, coords)
        assert result["confirmed"] is True
        assert result["framework"] == "flatpickr"
        anchor_name = await page.locator(f"xpath={result['anchor_xpath']}").get_attribute("name")
        assert anchor_name == "event_date"

    async def test_native_date_input_confirms_as_native(self, page):
        coords = await _center(page, "#dob")
        result = await self._probe(page, coords)
        assert result["confirmed"] is True
        assert result["framework"] == "native"

    async def test_plain_text_input_rejects(self, page):
        """The toolbar search box's container has no date input; the
        scan must NOT escape to body (three flatpickr inputs exist
        page-wide)."""
        coords = await _center(page, "#search_box")
        result = await self._probe(page, coords)
        assert result["confirmed"] is False


@pytest.mark.integration
class TestDatePickerDispatch:
    """STEP-0 end-to-end: payload carries the Assembler contract."""

    async def _dispatch(
        self, page, element_data, coords, description, vision_type_hint="date-picker"
    ):
        from browser_service.locators.smart_locator import (
            _generate_locators_from_element_data,
        )

        return await _generate_locators_from_element_data(
            page,
            element_data,
            "elem_1",
            description,
            expected_text=None,
            confirmed_coords=coords,
            vision_type_hint=vision_type_hint,
            page=page,
        )

    async def test_astpp_readonly_input_payload(self, page):
        coords = await _center(page, "#customer_cdr_from_date")
        element_data = {
            "tagName": "input",
            "id": "customer_cdr_from_date",
            "name": "callstart[]",
            "className": "text field form-control flatpickr-input",
            "textContent": "",
            "ariaLabel": "",
            "placeholder": "",
            "title": "",
            "role": "",
            "dataTestId": "",
            "type": "text",
            "xpath": "",
            "coordinates": {"x": coords[0], "y": coords[1]},
            "parentId": "filter-panel",
            "parentClass": "",
        }
        result = await self._dispatch(
            page,
            element_data,
            coords,
            "From Date filter for the CDR report",
            vision_type_hint=None,
        )
        assert result is not None and result["found"]
        assert result["best_locator"] == "id=customer_cdr_from_date"
        assert result["element_type"] == "date-picker"
        assert result["datepicker_framework"] == "flatpickr"
        # flatpickr must NOT leak into the dropdown routing field.
        assert result.get("dropdown_framework", "") == ""
        assert result["element_info"]["readonly"] is True
        assert result["stability"] == "stable"

    async def test_calendar_button_resolves_input_by_name(self, page):
        """Button clicked, input has no id; page has THREE flatpickr
        inputs so the sole-input fallback is ambiguous — the scoped
        name candidate must win."""
        coords = await _center(page, ".calendar-toggle")
        element_data = {
            "tagName": "button",
            "id": "",
            "name": "",
            "className": "calendar-toggle",
            "textContent": "",
            "ariaLabel": "",
            "placeholder": "",
            "title": "",
            "role": "",
            "dataTestId": "",
            "type": "button",
            "xpath": "",
            "coordinates": {"x": coords[0], "y": coords[1]},
            "parentId": "",
            "parentClass": "flatpickr-wrap",
        }
        result = await self._dispatch(
            page,
            element_data,
            coords,
            "calendar button for the event date",
        )
        assert result is not None and result["found"]
        assert result["best_locator"] == 'input.flatpickr-input[name="event_date"]'
        assert result["element_type"] == "date-picker"
        assert result["datepicker_framework"] == "flatpickr"

    async def test_native_date_input_falls_through_to_generic(self, page):
        """input[type=date]: Fill Text already works — the handler must
        NOT commit; the generic path keeps emitting the plain id."""
        coords = await _center(page, "#dob")
        element_data = {
            "tagName": "input",
            "id": "dob",
            "name": "dob",
            "className": "",
            "textContent": "",
            "ariaLabel": "",
            "placeholder": "",
            "title": "",
            "role": "",
            "dataTestId": "",
            "type": "date",
            "xpath": "",
            "coordinates": {"x": coords[0], "y": coords[1]},
            "parentId": "profile",
            "parentClass": "",
        }
        result = await self._dispatch(
            page,
            element_data,
            coords,
            "date of birth field",
            vision_type_hint=None,
        )
        assert result is not None and result["found"]
        assert result["best_locator"] == "#dob"  # generic id path, unchanged
        assert result.get("datepicker_framework") in (None, "")


def _file_url(name: str) -> str:
    return (FIXTURES_DIR / name).resolve().as_uri()


# The key set registration.py:_extract_dom_node_attributes builds, read from the element's own attributes.
ELEMENT_DATA_JS = """(el) => {
    const parts = [];
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
        let i = 1;
        for (let s = n.previousElementSibling; s; s = s.previousElementSibling) if (s.tagName === n.tagName) i++;
        parts.unshift(n.tagName.toLowerCase() + '[' + i + ']');
    }
    const g = (k) => el.getAttribute(k) || "";
    const p = el.parentElement;
    return { tagName: el.tagName.toLowerCase(), id: g("id"), name: g("name"), className: g("class"),
        ariaLabel: g("aria-label"), ariaInvalid: g("aria-invalid"), parentClassName: p ? (p.getAttribute("class") || "") : "",
        placeholder: g("placeholder"), title: g("title"), href: g("href"), role: g("role"),
        dataTestId: g("data-testid") || g("data-test"), dataTestAttr: "data-testid", type: g("type"), value: g("value"),
        xpath: parts.join('/'), backendNodeId: null, textContent: (el.textContent || "").trim().slice(0, 80) };
}"""

FRAME = 'iframe[id="app-frame"]'
TARGET = "#customer_cdr_from_date"
DESCRIPTION = "the From Date field"


async def _call(page, url, frame, target, description, action):
    """One find_unique_locator_action call as the agent makes it: page-absolute centre, production-shaped data."""
    await page.goto(url, wait_until="load")
    root = page.frame_locator(frame) if frame else page
    el = root.locator(target).first
    box = await el.bounding_box()
    data = await el.evaluate(ELEMENT_DATA_JS)
    return await find_unique_locator_action(
        x=box["x"] + box["width"] / 2,
        y=box["y"] + box["height"] / 2,
        element_id="elem_1",
        element_description=description,
        element_data=data,
        page=page,
        iframe_context=frame,
        action=action,
    )


@pytest.mark.integration
class TestDatePickerInFrame:
    """bs #39 item 1: a frame's date picker skips the top-document probe; the classifier alone commits."""

    async def test_framed_flatpickr_is_classified_without_the_probe(self, page):
        out = await _call(
            page, _file_url("date_picker_frame.html"), FRAME, TARGET, DESCRIPTION, "input"
        )
        assert out["found"] is True, out.get("error")
        assert out["datepicker_framework"] == "flatpickr"
        assert out["element_type"] == "date-picker"
        assert not out.get("dropdown_framework")
        assert out.get("select_id") is None
        assert out["best_locator"] == 'iframe[id="app-frame"] >>> id=customer_cdr_from_date'
        # as strong as the top-level answer for the re-registration downgrade guard (today: action_fit 'misfit')
        assert out["validated"] is True
        assert out.get("semantic_match") is not False
        assert out.get("action_fit") != "misfit"
        inner, _ = convert_to_playwright_locator(strip_frame(out["best_locator"], FRAME))
        assert await page.frame_locator(FRAME).locator(inner).count() == 1
        assert await page.locator(inner).count() == 0

    async def test_top_level_flatpickr_is_unchanged(self, page):
        out = await _call(page, _file_url("date_picker.html"), None, TARGET, DESCRIPTION, "input")
        assert out["best_locator"] == "id=customer_cdr_from_date"
        assert out["datepicker_framework"] == "flatpickr"
        assert out["element_type"] == "date-picker"

    async def test_framed_checkbox_still_runs_the_probe(self, page):
        # d skips the probe for a frame's date picker ONLY; every other type in a frame still probes.
        spy = AsyncMock(side_effect=dom_probe.probe_specialized_type)
        with patch.object(dom_probe, "probe_specialized_type", spy):
            out = await _call(
                page,
                _file_url("checkbox_gate_iframe_outer.html"),
                'iframe[id="prefs-frame"]',
                '[name="remember"]',
                "the Remember me checkbox",
                "click",
            )
        assert out["found"] is True, out.get("error")
        assert [c.kwargs.get("suspected_type") for c in spy.await_args_list] == ["checkbox"]


# ======================================================================
# Plumbing tripwires
# ======================================================================


class TestPlumbing:
    def test_element_type_enum_offers_date_picker(self):
        src = (REPO_ROOT / "browser_service" / "agent" / "registration.py").read_text(
            encoding="utf-8"
        )
        assert '"date-picker"' in src

    def test_framework_hint_enum_offers_flatpickr(self):
        src = (REPO_ROOT / "browser_service" / "agent" / "registration.py").read_text(
            encoding="utf-8"
        )
        assert '"flatpickr"' in src

    def test_the_type_lists_stand_only_in_the_schema(self):
        """The model reads the element types and frameworks from the action's own fields. A second list
        in the prompts once missed file-upload when the schema got it, so the prompts keep none."""
        schema = (REPO_ROOT / "browser_service" / "agent" / "registration.py").read_text(
            encoding="utf-8"
        )
        fields = schema[schema.index("element_type: Optional[") : schema.index("@field_validator(")]
        prompts = "".join(
            path.read_text(encoding="utf-8")
            for path in (REPO_ROOT / "browser_service" / "prompts").glob("*.py")
        )
        for name in ("date-picker", "file-upload", "flatpickr"):
            assert f'"{name}"' in fields
            assert name not in prompts


class _FakeContext:
    """search_context whose every locator matches exactly one element, with no readonly attribute."""

    def locator(self, _selector):
        node = MagicMock()
        node.count = AsyncMock(return_value=1)
        node.get_attribute = AsyncMock(return_value=None)
        return node


class TestRobotSafeCandidates:
    """bs #60: a candidate Robot Framework would change never wins the loop."""

    async def _find(self, input_id):
        from types import SimpleNamespace

        from browser_service.locators.handlers.date_picker import find_locator

        return await find_locator(
            page=None,
            element_data={
                "tagName": "input",
                "className": "flatpickr-input",
                "id": input_id,
                "name": "event_date",
            },
            type_info=SimpleNamespace(framework="flatpickr", confidence="high", signals=[]),
            element_id="elem_1",
            element_description="Event date",
            expected_text=None,
            search_context=_FakeContext(),
            iframe_context=None,
            confirmed_coords=None,
        )

    async def test_robot_variable_id_is_skipped_for_the_name_candidate(self):
        result = await self._find("${date}")
        assert result["best_locator"] == 'input.flatpickr-input[name="event_date"]'

    async def test_plain_id_still_wins(self):
        result = await self._find("event_date_id")
        assert result["best_locator"] == "id=event_date_id"
