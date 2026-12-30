"""
Unit tests for helper functions in browser_service.agent.registration.

Purpose: registration.py contains pure helper functions that extract DOM node
         attributes, detect iframe context, and resolve CDP URLs.  These are
         deterministic functions that don't require a live browser — they operate
         on mock objects.  A regression in any of these means locator extraction
         silently fails or CDP connections break.

Tests:
  _extract_dom_node_attributes: full attrs, missing, no attributes attr
  _dom_node_text: preferred accessor / fallback / None-defaulting / neither present
  _detect_iframe_context: inside/outside/by-name/ordinal/empty
  _extract_cdp_host_port: standard / no devtools
  cdp_url_of: direct / client / search / None / no shared-state side-effects
  _CDP_URL_PATTERN: valid / invalid patterns
"""

from unittest.mock import MagicMock, patch

import pytest


class TestExtractDomNodeAttributes:
    """Tests for _extract_dom_node_attributes."""

    def _get_fn(self):
        from browser_service.agent.registration import _extract_dom_node_attributes

        return _extract_dom_node_attributes

    def test_full_attributes(self):
        """All standard attributes extracted from a DOM node."""
        fn = self._get_fn()
        node = MagicMock()
        node.node_name = "INPUT"
        node.attributes = {
            "id": "search",
            "name": "q",
            "class": "form-input",
            "aria-label": "Search",
            "placeholder": "Type here...",
            "title": "Search box",
            "href": "",
            "role": "searchbox",
            "data-testid": "search-input",
            "type": "text",
            "value": "shoes",
        }
        node.xpath = "/html/body/form/input"

        result = fn(node)
        assert result["tagName"] == "input"
        assert result["id"] == "search"
        assert result["name"] == "q"
        assert result["className"] == "form-input"
        assert result["ariaLabel"] == "Search"
        assert result["placeholder"] == "Type here..."
        assert result["dataTestId"] == "search-input"
        assert result["type"] == "text"
        assert result["xpath"] == "/html/body/form/input"
        assert result["hasClickListener"] is False

    # --- bs #63: a listener on the node, its parent or its grandparent ---

    @staticmethod
    def _chain(*listeners):
        """A node whose parent chain carries ``listeners`` (own, parent, grandparent, ...)."""
        nodes = [MagicMock(attributes={}, node_name="TR", xpath="") for _ in listeners]
        for node, value in zip(nodes, listeners):
            node.has_js_click_listener = value
        for child, parent in zip(nodes, nodes[1:]):
            child.parent_node = parent
        nodes[-1].parent_node = None
        return nodes[0]

    def test_click_listener_true_only_when_true(self):
        fn = self._get_fn()
        assert fn(self._chain(True))["hasClickListener"] is True
        assert fn(self._chain(False))["hasClickListener"] is False
        absent = MagicMock(spec=["attributes", "node_name", "xpath", "parent_node"])
        absent.attributes, absent.node_name, absent.xpath, absent.parent_node = {}, "TR", "", None
        assert fn(absent)["hasClickListener"] is False
        # a MagicMock attribute is truthy and must not count
        assert fn(MagicMock(attributes={}, node_name="TR", xpath=""))["hasClickListener"] is False

    def test_click_listener_counts_the_parent_and_grandparent(self):
        fn = self._get_fn()
        assert fn(self._chain(False, True))["hasClickListener"] is True  # tbody above a tr
        assert fn(self._chain(False, False, True))["hasClickListener"] is True  # table above a tr
        assert fn(self._chain(False, False, False, True))["hasClickListener"] is False

    def test_missing_attributes_default_empty(self):
        """Missing attributes default to empty string."""
        fn = self._get_fn()
        node = MagicMock()
        node.node_name = "DIV"
        node.attributes = {"id": "main"}
        node.xpath = ""

        result = fn(node)
        assert result["name"] == ""
        assert result["className"] == ""
        assert result["ariaLabel"] == ""

    def test_no_attributes_property(self):
        """Node without 'attributes' attr → all empty."""
        fn = self._get_fn()
        node = MagicMock(spec=[])  # No attributes at all
        node.node_name = "SPAN"

        result = fn(node)
        assert result["tagName"] == "span"
        assert result["id"] == ""

    # --- C3: the source test attribute must be carried with the value ---

    def _make_node(self, attrs):
        node = MagicMock()
        node.node_name = "BUTTON"
        node.attributes = attrs
        node.xpath = ""
        return node

    def test_data_testid_carries_source_attr(self):
        """data-testid present → dataTestAttr names data-testid."""
        result = self._get_fn()(self._make_node({"data-testid": "login-btn"}))
        assert result["dataTestId"] == "login-btn"
        assert result["dataTestAttr"] == "data-testid"

    def test_data_test_only_carries_source_attr(self):
        """C3 regression: element with ONLY data-test must not be reported as
        data-testid — the emitter would build [data-testid=...] which matches
        0 elements and silently loses the hook."""
        result = self._get_fn()(self._make_node({"data-test": "login-btn"}))
        assert result["dataTestId"] == "login-btn"
        assert result["dataTestAttr"] == "data-test"

    def test_both_test_attrs_prefer_data_testid(self):
        result = self._get_fn()(self._make_node({"data-testid": "tid", "data-test": "t"}))
        assert result["dataTestId"] == "tid"
        assert result["dataTestAttr"] == "data-testid"

    def test_neither_test_attr_defaults(self):
        result = self._get_fn()(self._make_node({"id": "x"}))
        assert result["dataTestId"] == ""
        assert result["dataTestAttr"] == "data-testid"

    # --- Task G (nlrf G7): aria-invalid rides the extraction pipe ---

    def test_aria_invalid_extracted(self):
        """aria-invalid is the ARIA state signal for invalid fields —
        nlrf's state-verification assembler emits a Get Attribute
        assertion when the observed field carries it, covering sites
        that mark errors via ARIA instead of a CSS class."""
        result = self._get_fn()(self._make_node({"id": "email", "aria-invalid": "true"}))
        assert result["ariaInvalid"] == "true"

    def test_aria_invalid_defaults_empty(self):
        """Fields without the attribute must report empty string, not
        raise — most elements never set aria-invalid."""
        result = self._get_fn()(self._make_node({"id": "email"}))
        assert result["ariaInvalid"] == ""

    # --- Task G parent scan: Bootstrap-3-style parent-level error marker ---

    def test_parent_class_extracted(self):
        """Bootstrap 3 marks invalid fields on the PARENT div
        (form-group has-error) — the field's own class list stays clean.
        The extractor must carry the immediate parent's classes so nlrf's
        marker scan can cover that convention (JS-extraction element_data
        producers already emit parentClassName; this aligns the DOM-node
        path)."""
        parent = MagicMock()
        parent.attributes = {"class": "form-group has-error"}
        node = self._make_node({"id": "email", "class": "form-control"})
        node.parent_node = parent
        result = self._get_fn()(node)
        assert result["parentClassName"] == "form-group has-error"

    def test_parent_class_defaults_empty_without_parent(self):
        """Root-level elements (no parent) must report empty string."""
        node = self._make_node({"id": "email"})
        node.parent_node = None
        result = self._get_fn()(node)
        assert result["parentClassName"] == ""

    def test_parent_class_defaults_empty_without_parent_attributes(self):
        """A parent node without an attributes dict must not raise."""
        parent = MagicMock(spec=[])
        node = self._make_node({"id": "email"})
        node.parent_node = parent
        result = self._get_fn()(node)
        assert result["parentClassName"] == ""

    # --- K v1: the indexed node's CDP identity rides along ---

    def test_backend_node_id_carried_when_int(self):
        fn = self._get_fn()
        node = MagicMock()
        node.node_name = "A"
        node.attributes = {}
        node.xpath = "html/body/aside/nav/ul/li[8]/a"
        node.backend_node_id = 230
        assert fn(node)["backendNodeId"] == 230

    def test_backend_node_id_none_when_not_an_int(self):
        """A MagicMock attribute is not an id — it must never reach a CDP call."""
        fn = self._get_fn()
        node = MagicMock()
        node.node_name = "A"
        node.attributes = {}
        node.xpath = ""
        assert fn(node)["backendNodeId"] is None

    def test_backend_node_id_none_when_absent(self):
        fn = self._get_fn()
        node = MagicMock(spec=[])
        node.node_name = "SPAN"
        assert fn(node)["backendNodeId"] is None

    def test_backend_node_id_bool_is_not_an_id(self):
        fn = self._get_fn()
        node = MagicMock()
        node.node_name = "A"
        node.attributes = {}
        node.xpath = ""
        node.backend_node_id = True
        assert fn(node)["backendNodeId"] is None


class TestDomNodeText:
    """Tests for _dom_node_text.

    browser-use returns None from both text accessors for a text-less node
    (icon button, image). Three call sites store the result as textContent and
    a downstream log line slices it, so None crashes the extraction. The
    contract this pins is narrow and total: the return is ALWAYS a str.
    """

    def _get_fn(self):
        from browser_service.agent.registration import _dom_node_text

        return _dom_node_text

    def test_meaningful_text_returned(self):
        node = MagicMock(spec=["get_meaningful_text_for_llm"])
        node.get_meaningful_text_for_llm.return_value = "Sign in"
        assert self._get_fn()(node) == "Sign in"

    def test_meaningful_text_none_becomes_empty_string(self):
        """The None-crash this helper exists to prevent."""
        node = MagicMock(spec=["get_meaningful_text_for_llm"])
        node.get_meaningful_text_for_llm.return_value = None
        assert self._get_fn()(node) == ""

    def test_falls_back_to_children_text(self):
        node = MagicMock(spec=["get_all_children_text"])
        node.get_all_children_text.return_value = "Add to cart"
        assert self._get_fn()(node) == "Add to cart"

    def test_children_text_none_becomes_empty_string(self):
        node = MagicMock(spec=["get_all_children_text"])
        node.get_all_children_text.return_value = None
        assert self._get_fn()(node) == ""

    def test_meaningful_text_wins_when_both_present(self):
        """Mirrors the if/elif the three call sites used: the fallback is only
        consulted when the preferred accessor is absent, NOT when it is empty."""
        node = MagicMock(spec=["get_meaningful_text_for_llm", "get_all_children_text"])
        node.get_meaningful_text_for_llm.return_value = ""
        node.get_all_children_text.return_value = "children text"
        assert self._get_fn()(node) == ""
        node.get_all_children_text.assert_not_called()

    def test_neither_accessor_returns_empty_string(self):
        """A node exposing neither accessor must still yield a str, not None."""
        assert self._get_fn()(MagicMock(spec=[])) == ""

    @pytest.mark.parametrize(
        "spec, value",
        [
            (["get_meaningful_text_for_llm"], None),
            (["get_all_children_text"], None),
            ([], None),
        ],
    )
    def test_return_is_always_str(self, spec, value):
        """The one invariant every call site depends on."""
        node = MagicMock(spec=spec)
        for name in spec:
            getattr(node, name).return_value = value
        assert isinstance(self._get_fn()(node), str)


@pytest.mark.parametrize(
    "attributes, want",
    [
        ({"data-qa": "save"}, ("data-qa", "save")),
        ({"data-cy": "save"}, ("data-cy", "save")),
        ({"data-cy": "c", "data-qa": "q", "data-test": "t"}, ("data-test", "t")),
        ({"data-cy": "c", "data-qa": "q", "data-testid": ""}, ("data-qa", "q")),
        ({"data-automation-id": "save"}, ("data-testid", "")),
        ({}, ("data-testid", "")),
    ],
)
def test_the_test_hook_is_told_with_its_own_name(attributes, want):
    """bs #59: an icon or a field with only data-qa or data-cy lost its hook when the call held no words."""
    from browser_service.agent.registration import _extract_dom_node_attributes

    node = MagicMock(node_name="BUTTON", attributes=attributes)
    data = _extract_dom_node_attributes(node)
    assert (data["dataTestAttr"], data["dataTestId"]) == want


class TestDetectIframeContext:
    """Tests for _detect_iframe_context."""

    def test_a_frame_of_a_frameset(self):
        """bs #92: a click by number in a <frame> was looked for in the page around it."""
        frames = [self._make_iframe_element(x, 0, 500, 900) for x in (0, 500)]
        for frame in frames:
            frame.node_name = "FRAME"
        fn = self._get_fn()
        assert fn(dict(enumerate(frames)), (700, 50))[0] == "frame >> nth=1"
        frames[1].attributes["name"] = "right"
        assert fn(dict(enumerate(frames)), (700, 50))[0] == 'frame[name="right"]'
        # an <iframe> before them does not move the place among the <frame>s
        frames[1].attributes["name"] = ""
        frames.insert(0, self._make_iframe_element(0, 950, 10, 10))
        assert fn(dict(enumerate(frames)), (700, 50))[0] == "frame >> nth=1"
        assert fn(dict(enumerate(frames)), (5, 955))[0] == "iframe >> nth=0"
        assert fn(dict(enumerate(frames)), (1200, 50)) == (None, None)

    def _get_fn(self):
        from browser_service.agent.registration import _detect_iframe_context

        return _detect_iframe_context

    def _make_iframe_element(
        self, x, y, w, h, iframe_id="", iframe_name="", iframe_title="", iframe_class=""
    ):
        elem = MagicMock()
        elem.node_name = "iframe"
        pos = MagicMock()
        pos.x = x
        pos.y = y
        pos.width = w
        pos.height = h
        elem.absolute_position = pos
        elem.attributes = {
            "id": iframe_id,
            "name": iframe_name,
            "title": iframe_title,
            "class": iframe_class,
        }
        return elem

    def test_coords_inside_iframe_by_id(self):
        """Coordinates inside an iframe with id → returns iframe[id='...']."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 800, 600, iframe_id="main-frame")
        selector_map = {0: iframe}

        locator, iframe_id = fn(selector_map, (400, 300))
        assert locator is not None
        assert "main-frame" in locator
        assert iframe_id == "main-frame"

    def test_coords_outside_iframe(self):
        """Coordinates outside all iframes → (None, None)."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 100, 100, iframe_id="small")
        selector_map = {0: iframe}

        locator, iframe_id = fn(selector_map, (500, 500))
        assert locator is None
        assert iframe_id is None

    def test_iframe_by_name(self):
        """Iframe with name (no id) → iframe[name='...']."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 800, 600, iframe_name="content")
        selector_map = {0: iframe}

        locator, iframe_id = fn(selector_map, (100, 100))
        assert "name" in locator
        assert "content" in locator

    def test_iframe_ordinal_fallback(self):
        """Iframe without id or name → ordinal-based selector."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 800, 600)
        selector_map = {0: iframe}

        locator, _ = fn(selector_map, (100, 100))
        assert "iframe" in locator
        assert "nth=" in locator

    # --- G6 / Task F: title and class before the ordinal fallback -------
    # The ordinal shifts when an async third-party iframe (ASTPP:
    # #jsd-widget support chat) loads at a different moment between
    # discovery and RF runtime — iframe >> nth=N then points at a
    # DIFFERENT frame. A stable title/class names the frame by what it
    # is instead of where it sits.

    def test_iframe_by_title(self):
        """CKEditor case: no id/name, stable title → iframe[title=...]."""
        fn = self._get_fn()
        editor = self._make_iframe_element(
            0,
            0,
            800,
            600,
            iframe_title="Rich Text Editor, template",
            iframe_class="cke_wysiwyg_frame cke_reset",
        )
        widget = self._make_iframe_element(900, 900, 50, 50, iframe_id="jsd-widget")
        locator, _ = fn({0: editor, 1: widget}, (100, 100))
        assert locator == 'iframe[title="Rich Text Editor, template"]'

    def test_title_quotes_escaped(self):
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 800, 600, iframe_title='He said "hi"')
        locator, _ = fn({0: iframe}, (100, 100))
        assert locator == "iframe[title='He said \"hi\"']"

    def test_id_robot_would_change_falls_through_to_name(self):
        """bs #60: an id holding both quote kinds cannot be quoted — the frame is kept."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(
            0, 0, 800, 600, iframe_id="a\"b'c", iframe_name="payframe"
        )
        locator, _ = fn({0: iframe}, (100, 100))
        assert locator == 'iframe[name="payframe"]'

    def test_id_and_name_robot_would_change_fall_through_to_title(self):
        fn = self._get_fn()
        iframe = self._make_iframe_element(
            0,
            0,
            800,
            600,
            iframe_id="a\"b'c",
            iframe_name="a  b",
            iframe_title="Payment",
        )
        locator, _ = fn({0: iframe}, (100, 100))
        assert locator == 'iframe[title="Payment"]'

    def test_dynamic_title_skipped(self):
        """A data-bound title (date) dies next session → not an anchor."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 800, 600, iframe_title="Report 2026-07-08")
        locator, _ = fn({0: iframe}, (100, 100))
        assert "nth=" in locator

    def test_duplicate_title_skipped(self):
        """Two iframes sharing a title → frame_locator would be ambiguous."""
        fn = self._get_fn()
        a = self._make_iframe_element(0, 0, 400, 600, iframe_title="Ad")
        b = self._make_iframe_element(500, 0, 400, 600, iframe_title="Ad")
        locator, _ = fn({0: a, 1: b}, (100, 100))
        assert "nth=" in locator

    def test_iframe_by_unique_stable_class(self):
        """No id/name/title → first stable, unique, identifier-shaped class."""
        fn = self._get_fn()
        editor = self._make_iframe_element(
            0, 0, 800, 600, iframe_class="cke_wysiwyg_frame cke_reset"
        )
        widget = self._make_iframe_element(900, 900, 50, 50, iframe_class="jsd-frame")
        locator, _ = fn({0: editor, 1: widget}, (100, 100))
        assert locator == "iframe.cke_wysiwyg_frame"

    def test_volatile_class_skipped(self):
        """An init-order counter class (cke_1) is dead next session —
        the scorer must veto it (couples with the cke_\\d+ scorer rule)."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 800, 600, iframe_class="cke_1")
        locator, _ = fn({0: iframe}, (100, 100))
        assert "nth=" in locator

    def test_volatile_class_skipped_next_class_used(self):
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 800, 600, iframe_class="cke_1 cke_wysiwyg_frame")
        locator, _ = fn({0: iframe}, (100, 100))
        assert locator == "iframe.cke_wysiwyg_frame"

    def test_non_identifier_class_skipped(self):
        """Tailwind-style class (w-1/2) is not a valid bare .class selector."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(0, 0, 800, 600, iframe_class="w-1/2")
        locator, _ = fn({0: iframe}, (100, 100))
        assert "nth=" in locator

    def test_shared_class_skipped(self):
        """A class carried by another iframe too is ambiguous → ordinal."""
        fn = self._get_fn()
        a = self._make_iframe_element(0, 0, 400, 600, iframe_class="widget-frame")
        b = self._make_iframe_element(500, 0, 400, 600, iframe_class="widget-frame extra")
        locator, _ = fn({0: a, 1: b}, (100, 100))
        assert "nth=" in locator

    def test_id_still_wins_over_title(self):
        """Cascade order unchanged at the top: id beats title/class."""
        fn = self._get_fn()
        iframe = self._make_iframe_element(
            0,
            0,
            800,
            600,
            iframe_id="main-frame",
            iframe_title="Rich Text Editor",
            iframe_class="cke_wysiwyg_frame",
        )
        locator, _ = fn({0: iframe}, (100, 100))
        assert locator == 'iframe[id="main-frame"]'

    def test_ordinal_counts_prior_iframes(self):
        """The ordinal fallback still counts iframes in selector_map order."""
        fn = self._get_fn()
        first = self._make_iframe_element(900, 900, 50, 50)  # not containing
        second = self._make_iframe_element(0, 0, 800, 600)  # target, bare
        locator, _ = fn({0: first, 1: second}, (100, 100))
        assert locator == "iframe >> nth=1"

    def test_empty_selector_map(self):
        """None or empty selector_map → (None, None)."""
        fn = self._get_fn()
        assert fn(None, (100, 100)) == (None, None)
        assert fn({}, (100, 100)) == (None, None)

    def test_none_coords(self):
        """None coordinates → (None, None)."""
        fn = self._get_fn()
        assert fn({0: MagicMock()}, None) == (None, None)


class TestCdpUrlHelpers:
    """Tests for CDP URL extraction and cache management."""

    def test_extract_cdp_host_port(self):
        """Extracts ws://host:port from full CDP URL."""
        from browser_service.browser.browser_use_link import _extract_cdp_host_port

        result = _extract_cdp_host_port("ws://127.0.0.1:9222/devtools/browser/abc-123")
        assert result == "ws://127.0.0.1:9222"

    def test_extract_cdp_host_port_no_devtools(self):
        """URL without /devtools/ returns as-is."""
        from browser_service.browser.browser_use_link import _extract_cdp_host_port

        result = _extract_cdp_host_port("ws://localhost:9222")
        assert result == "ws://localhost:9222"

    def test_get_cdp_url_direct(self):
        """Strategy 1: Direct cdp_url attribute."""
        from browser_service.browser.browser_use_link import cdp_url_of

        session = MagicMock()
        session.cdp_url = "ws://127.0.0.1:9222/devtools/browser/abc"
        result = cdp_url_of(session)
        assert result == session.cdp_url

    def test_get_cdp_url_from_client(self):
        """Strategy 2: cdp_client.url attribute."""
        from browser_service.browser.browser_use_link import cdp_url_of

        session = MagicMock(spec=["cdp_client"])
        session.cdp_url = None  # Force strategy 1 to skip
        del session.cdp_url
        session.cdp_client = MagicMock()
        session.cdp_client.url = "ws://127.0.0.1:9333/devtools/browser/xyz"
        result = cdp_url_of(session)
        assert result == "ws://127.0.0.1:9333/devtools/browser/xyz"

    def test_get_cdp_url_does_not_write_shared_cleanup_globals(self):
        """cdp_url_of must not mutate module-level globals in cleanup.py.

        In concurrent mode, _store_cdp_port_for_cleanup() had 'last writer wins'
        semantics: any task resolving its CDP URL could overwrite _tracked_cdp_port
        and _tracked_browser_pid in cleanup.py, silently redirecting another task's
        fallback cleanup target to the wrong browser.

        The function is now a pure reader — it returns the URL without side-effects.
        """
        import browser_service.browser.cleanup as cleanup_mod
        from browser_service.browser.browser_use_link import cdp_url_of

        # Reset global state to a known baseline
        original_port = cleanup_mod._tracked_cdp_port
        original_pid = cleanup_mod._tracked_browser_pid
        cleanup_mod._tracked_cdp_port = "sentinel-port"
        cleanup_mod._tracked_browser_pid = 99999
        try:
            session = MagicMock()
            session.cdp_url = "ws://127.0.0.1:9222/devtools/browser/abc"
            cdp_url_of(session)

            # Globals must be untouched
            assert cleanup_mod._tracked_cdp_port == "sentinel-port", (
                "cdp_url_of must not write to cleanup._tracked_cdp_port"
            )
            assert cleanup_mod._tracked_browser_pid == 99999, (
                "cdp_url_of must not write to cleanup._tracked_browser_pid"
            )
        finally:
            cleanup_mod._tracked_cdp_port = original_port
            cleanup_mod._tracked_browser_pid = original_pid

    def test_get_cdp_url_none_session(self):
        """None session → None."""
        from browser_service.browser.browser_use_link import cdp_url_of

        assert cdp_url_of(None) is None

    def test_cdp_url_pattern_valid(self):
        """CDP URL regex matches valid WebSocket DevTools URLs."""
        from browser_service.browser.browser_use_link import _CDP_URL_PATTERN

        assert _CDP_URL_PATTERN.match("ws://127.0.0.1:9222/devtools/browser/abc")
        assert _CDP_URL_PATTERN.match("wss://host:443/devtools/browser/xyz")

    def test_cdp_url_pattern_invalid(self):
        """CDP URL regex rejects non-CDP strings."""
        from browser_service.browser.browser_use_link import _CDP_URL_PATTERN

        assert _CDP_URL_PATTERN.match("http://localhost:9222") is None
        assert _CDP_URL_PATTERN.match("not-a-url") is None


class TestNoCacheGlobals:
    """Verify removed module-level globals and shared-state helpers are gone."""

    def test_no_cache_globals(self):
        """Module must not export any of the removed cache globals."""
        import browser_service.agent.registration as reg

        removed = [
            "_playwright_instance_cache",
            "_connected_browser_cache",
            "_cache_cdp_url",
            "_cache_initialized",
            "_cache_lock",
        ]
        for name in removed:
            assert not hasattr(reg, name), f"Removed global still present: {name}"

    def test_cleanup_playwright_cache_removed(self):
        """cleanup_playwright_cache must not exist (was module-cache-specific)."""
        import browser_service.agent.registration as reg

        assert not hasattr(reg, "cleanup_playwright_cache")

    def test_invalidate_playwright_cache_removed(self):
        """invalidate_playwright_cache must not exist (was module-cache-specific)."""
        import browser_service.agent.registration as reg

        assert not hasattr(reg, "invalidate_playwright_cache")

    def test_store_cdp_port_for_cleanup_removed(self):
        """_store_cdp_port_for_cleanup must not exist.

        This function was removed because it wrote to module-level globals in
        cleanup.py (_tracked_cdp_port, _tracked_browser_pid). Under concurrent
        load the 'last writer wins', causing one task's cleanup to target another
        task's browser. cdp_url_of is now a pure reader.
        """
        import browser_service.agent.registration as reg

        assert not hasattr(reg, "_store_cdp_port_for_cleanup"), (
            "_store_cdp_port_for_cleanup was re-introduced; it writes to shared "
            "module-level globals in cleanup.py which is unsafe for concurrent tasks."
        )


class TestCollectionFlag:
    """The is_collection the finder gets: many matches are for a group only (plan 2026-12-23, A2)."""

    WORDS, PLAIN = "table rows with data", "the newest entry"

    @pytest.mark.parametrize(
        "flag, group, action, description, anchor, settled",
        [
            # the agent's own True always allows
            (True, None, "get_text", PLAIN, None, True),
            (True, False, "get_text", PLAIN, None, True),
            (True, False, "click", PLAIN, None, True),
            # the plan's mark allows, a wrong False included (bench q06) ...
            (None, True, "get_text", PLAIN, None, True),
            (False, True, "get_attribute", PLAIN, None, True),
            # ... but a performed step acts on one element
            (None, True, "click", PLAIN, None, False),
            (False, True, "input", PLAIN, None, False),
            # an empty flag means one element
            (None, False, "get_text", WORDS, None, False),
            (None, None, "get_text", PLAIN, None, False),
            (False, None, "get_text", WORDS, None, False),
            # an older NLRF sends no mark: the description's words keep voting, a named row wins
            (None, None, "get_text", WORDS, None, None),
            (None, None, "click", WORDS, None, None),
            (None, None, "get_text", WORDS, "Smith", False),
        ],
    )
    def test_table(self, flag, group, action, description, anchor, settled):
        from browser_service.agent.registration import _collection_flag

        assert _collection_flag(flag, group, action, description, anchor) is settled
