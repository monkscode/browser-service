"""The page list the model reads: one-character texts, the shadow mark (NLRF 2.0, 1a).

The page nodes here are browser-use's own classes, built by hand, so the installed browser-use writes the list.
``test_live_page_list.py`` does the same on real pages. After a browser-use bump a red test here means: read
``DOMTreeSerializer`` again, then change ``page_list.py`` or delete it.
"""

import logging

import pytest
from browser_use.dom.serializer.serializer import DOMTreeSerializer
from browser_use.dom.views import (
    EnhancedAXNode,
    EnhancedDOMTreeNode,
    EnhancedSnapshotNode,
    NodeType,
)

from browser_service.agent import page_list
from browser_service.locators.hidden_value import SECRET_MARK


@pytest.fixture(autouse=True)
def plain_list(monkeypatch):
    """browser-use's own functions at the start of each test, whatever ran before."""
    for name in ("_create_simplified_tree", "serialize_tree"):
        own = getattr(DOMTreeSerializer, name)
        own = getattr(own, "__wrapped__", own)
        monkeypatch.setattr(
            DOMTreeSerializer, name, staticmethod(own) if name == "serialize_tree" else own
        )
    monkeypatch.setattr(DOMTreeSerializer, page_list._INSTALLED, False, raising=False)


def node(name, *children, visible=True, value="", root=None, roots=(), **attributes):
    kind = {"#text": NodeType.TEXT_NODE, "#root": NodeType.DOCUMENT_FRAGMENT_NODE}
    node.last += 1
    made = EnhancedDOMTreeNode(
        node_id=node.last,
        backend_node_id=node.last,
        node_type=kind.get(name, NodeType.ELEMENT_NODE),
        node_name=name,
        node_value=value,
        attributes=attributes,
        is_scrollable=False,
        is_visible=visible,
        absolute_position=None,
        target_id="t",
        frame_id=None,
        session_id=None,
        content_document=None,
        shadow_root_type=root,
        shadow_roots=list(roots),
        parent_node=None,
        children_nodes=list(children),
        ax_node=None,
        snapshot_node=EnhancedSnapshotNode(None, None, None, None, None, None, None, None),
    )
    for child in (*children, *roots):
        child.parent_node = made
    return made


node.last = 0


def text(value, visible=True):
    return node("#text", value=value, visible=visible)


def written(*children):
    state, _ = DOMTreeSerializer(node("BODY", *children)).serialize_accessible_elements()
    return state.llm_representation()


SHAPES = {
    "a plain text": lambda t: [node("P", text(t))],
    "a button": lambda t: [node("BUTTON", text(t))],
    "spaces around it": lambda t: [node("P", text(f"\n  {t} "))],
    "a hidden text": lambda t: [node("P", text(t, visible=False))],
    "a hidden parent": lambda t: [node("DIV", text(t, visible=False), visible=False)],
    "a parent without a box": lambda t: [node("DIV", node("BUTTON", text(t)), visible=False)],
    "a parent kept for its text": lambda t: [node("DIV", text(t), visible=False)],
    "an excluded part": lambda t: [node("DIV", text(t), **{"data-browser-use-exclude": "true"})],
    "a script": lambda t: [node("SCRIPT", text(t))],
    "a drawing": lambda t: [node("svg", node("text", text(t)))],
    "a drawing with its own text": lambda t: [node("svg", text(t))],
    "a shadow root": lambda t: [node("DIV", roots=[node("#root", text(t), root="open")])],
}


@pytest.mark.parametrize("shape", SHAPES)
def test_one_character_is_written_like_two(shape):
    page_list.show_the_whole_page()
    one, two = (written(*SHAPES[shape](t), node("P", text("end"))) for t in ("7", "77"))
    without_numbers = [
        "\n".join(line.split("]")[-1] for line in shown.split("\n")) for shown in (one, two)
    ]
    assert without_numbers[0].replace("7", "77") == without_numbers[1]


@pytest.mark.parametrize("flag", ["excluded_by_parent", "should_display", "ignored_by_paint_order"])
def test_what_browser_use_leaves_out_stays_out(flag):
    """The same flag on a text of one and of two characters, and on the element that holds it."""
    page_list.show_the_whole_page()
    for holder in (False, True):
        shown = []
        for value in ("7", "77"):
            state, _ = DOMTreeSerializer(node("P", text(value))).serialize_accessible_elements()
            marked = state._root if holder else state._root.children[0]
            setattr(marked, flag, flag != "should_display")
            shown.append(state.llm_representation())
        one, two = shown
        assert one.replace("7", "77") == two


def test_a_key_of_a_calculator_has_its_text():
    page_list.show_the_whole_page()
    shown = written(node("BUTTON", text("=")), node("BUTTON", text("10")), node("P", text("7")))
    assert [line.strip() for line in shown.split("\n") if "[" not in line] == ["=", "10", "7"]


TABLES = {
    # browser-use takes each of these for a control
    "a table": lambda t: node("TR", node("TD", t, onclick="1"), onclick="1"),
    "a grid by its roles": lambda t: node("DIV", node("DIV", t, role="gridcell"), role="row"),
    "a click listener round the table": lambda t: node(
        "DIV", node("TR", node("TD", t)), onclick="1"
    ),
    "a frame": lambda t: node("IFRAME", node("P", t), tabindex="0"),
}


@pytest.mark.parametrize("shape", TABLES)
def test_a_big_table_never_uses_up_the_texts_of_the_controls_under_it(shape):
    page_list.show_the_whole_page()
    cells = [TABLES[shape](text("7")) for _ in range(page_list.MAX_ELSEWHERE + 50)]
    keys = [node("BUTTON", node("SPAN", text("="))) for _ in range(page_list.MAX_IN_CONTROLS + 50)]
    tree = DOMTreeSerializer(node("BODY", *cells, *keys, node("BUTTON", text("Save"))))
    for _ in range(2):  # counted anew for every list
        state, _timing = tree.serialize_accessible_elements()
        lines = [line.strip() for line in state.llm_representation().split("\n")]
        assert lines.count("7") == page_list.MAX_ELSEWHERE
        assert lines.count("=") == page_list.MAX_IN_CONTROLS
        assert lines[-1] == "Save"


def test_a_control_in_a_cell_is_a_control():
    page_list.show_the_whole_page()
    days = [node("TD", node("A", text("5"))) for _ in range(page_list.MAX_ELSEWHERE + 50)]
    assert written(*days).count("5\n") + 1 >= len(days)


def test_only_a_shadow_root_of_the_page_is_marked():
    page_list.show_the_whole_page()
    hosts = {
        kind: node("BUTTON", roots=[node("#root", text("in it"), root=kind)], title=kind)
        for kind in ("user-agent", "open", "closed")
    }
    lines = {
        kind: next(line for line in written(host).split("\n") if "<button" in line)
        for kind, host in hosts.items()
    }
    assert "SHADOW" not in lines["user-agent"]
    assert lines["open"].startswith("|SHADOW(open)|[")
    assert lines["closed"].startswith("|SHADOW(closed)|[")


@pytest.mark.parametrize("marked", [False, True])
def test_a_marked_list_shows_none_of_its_options(marked):
    """browser-use writes the first options into the line of the <select> itself."""
    assert page_list.show_the_whole_page()
    more = {SECRET_MARK: ""} if marked else {}
    select = node("SELECT", node("OPTION", text("Zq131")), title="Key", **more)
    select.ax_node = EnhancedAXNode("1", False, "combobox", None, None, None, ["2"])
    shown = written(select)
    assert "compound_components" in shown
    assert "Key" in shown
    assert ("Zq131" in shown) is not marked


def test_a_second_call_changes_nothing(caplog):
    with caplog.at_level(logging.WARNING):
        assert page_list.show_the_whole_page()
        first = (DOMTreeSerializer._create_simplified_tree, DOMTreeSerializer.serialize_tree)
        assert page_list.show_the_whole_page()
    assert first == (DOMTreeSerializer._create_simplified_tree, DOMTreeSerializer.serialize_tree)
    assert not caplog.records


def test_the_installed_browser_use_still_needs_and_takes_the_change():
    """Goes red on a bump that moves the two functions, and on one that shows such a text by itself."""
    assert written(node("P", text("7")), node("P", text("77"))) == "77"
    assert page_list.show_the_whole_page()
    assert written(node("P", text("7")), node("P", text("77"))) == "7\n77"


def _gone(monkeypatch):
    monkeypatch.delattr(DOMTreeSerializer, "serialize_tree")


def _other_arguments(monkeypatch):
    monkeypatch.setattr(DOMTreeSerializer, "_create_simplified_tree", lambda self, node: None)


def _not_static(monkeypatch):
    def serialize_tree(self, node, include_attributes, depth=0):
        return ""

    monkeypatch.setattr(DOMTreeSerializer, "serialize_tree", serialize_tree)


def _another_node(monkeypatch):
    from browser_use.dom import views

    monkeypatch.setattr(views, "SimplifiedNode", NodeType)


def _no_click_test(monkeypatch):
    monkeypatch.delattr(DOMTreeSerializer, "_is_interactive_cached")


@pytest.mark.parametrize(
    "change", [_gone, _other_arguments, _not_static, _another_node, _no_click_test]
)
def test_another_browser_use_keeps_its_plain_list(change, monkeypatch, caplog):
    change(monkeypatch)
    before = dict(vars(DOMTreeSerializer))
    with caplog.at_level(logging.INFO):
        assert page_list.show_the_whole_page() is False
    assert dict(vars(DOMTreeSerializer)) == before
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "(signal: page-list-plain)" in record.getMessage()
