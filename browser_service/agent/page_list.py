"""The page list the model reads, with what browser-use 0.13.7 leaves out of it.

browser-use drops every text of ONE character: a calculator key reads ``[14]<button />``, and so do a day, a page
number or an arrow, so the model guesses the number. It also marks every form field as a shadow host, for the
browser's own inner part, and models search the page for shadow roots that are not there.

No public setting covers either, so ``show_the_whole_page`` wraps the two functions of browser-use's list writer.
What is visible, hidden, excluded or numbered stays browser-use's decision.

Referenced by: browser_service/tasks/workflow.py (before the agent is made).
Depends on: browser-use's DOMTreeSerializer (private functions: tests/test_agent/test_page_list.py goes red on a
bump that changes them).
"""

import functools
import inspect
import logging

logger = logging.getLogger(__name__)

# Every call pays for the list again, and a big table of digits has thousands of these texts: at most so many are
# written, in page order, counted apart so that a table never uses up the texts of the controls under it.
# shortcut: a grid of plain clickable <div>s (900 seats) uses up the controls' share, and the keys under it lose
# their text; upgrade when a real page shows it.
MAX_IN_CONTROLS = 500
MAX_ELSEWHERE = 300
# browser-use takes these for controls too, and so may a click listener on the whole table or page round them.
_NO_CONTROL_TAGS = {"tr", "td", "th", "iframe", "frame"}
_NO_CONTROL_ROLES = {"row", "cell", "gridcell"}

# browser-use cuts the list after 40,000 characters and the model never sees the rest. Room for the texts added
# here, so that a control the model saw before is not pushed out of the list.
MAX_LIST_CHARS = 50_000

_INSTALLED = "_whole_page_list"


def show_the_whole_page() -> bool:
    """Make browser-use write one-character texts, and mark only the page's own shadow roots.

    Holds for the whole process; a second call changes nothing. False, with a warning, when browser-use is not
    the one this was written for: the agent then reads the plain list.
    """
    try:
        from browser_use.dom.serializer.serializer import DOMTreeSerializer
        from browser_use.dom.views import NodeType, SimplifiedNode

        if getattr(DOMTreeSerializer, _INSTALLED, False):
            return True
        build, write = DOMTreeSerializer._create_simplified_tree, DOMTreeSerializer.serialize_tree
        clickable = DOMTreeSerializer._is_interactive_cached
        takes = [
            list(inspect.signature(f).parameters) for f in (build, write, SimplifiedNode, clickable)
        ]
        if takes[:2] + takes[3:] != [
            ["self", "node", "depth"],
            ["node", "include_attributes", "depth"],
            ["self", "node"],
        ] or not {"original_node", "children", "is_shadow_host", "excluded_by_parent"} <= set(
            takes[2]
        ):
            raise TypeError(f"its list writer takes {takes}")
    except Exception as e:
        logger.warning(
            f"browser-use has changed, the model reads its plain page list ({type(e).__name__}: {e}) "
            "(signal: page-list-plain)"
        )
        return False

    def left_out(node) -> bool:
        """A visible text browser-use drops only because it has one character."""
        return bool(
            node.node_type == NodeType.TEXT_NODE
            and node.snapshot_node
            and node.is_visible
            and len((node.node_value or "").strip()) == 1
        )

    def has_room(self, node) -> bool:
        """Count this text, in a control or elsewhere; False when its share is used up."""
        in_control, around = False, node.parent_node
        while around is not None and not in_control:
            if around.node_type == NodeType.ELEMENT_NODE:
                role = (around.attributes or {}).get("role")
                if around.tag_name in _NO_CONTROL_TAGS or role in _NO_CONTROL_ROLES:
                    break
                in_control = self._is_interactive_cached(around)
            around = around.parent_node
        self._one_character_texts[in_control] += 1
        most = MAX_IN_CONTROLS if in_control else MAX_ELSEWHERE
        return self._one_character_texts[in_control] <= most

    @functools.wraps(build)
    def _create_simplified_tree(self, node, depth=0):
        if node is self.root_node:
            self._one_character_texts = {True: 0, False: 0}
        made = build(self, node, depth)
        if made is None:
            if left_out(node) and has_room(self, node):
                return SimplifiedNode(original_node=node, children=[])
            return None
        if made.is_shadow_host:
            # Read by the two places that tell the model of shadow roots (the list and <page_stats>), no other.
            made.is_shadow_host = any(
                child.node_type == NodeType.DOCUMENT_FRAGMENT_NODE
                and child.shadow_root_type != "user-agent"
                for child in node.children_and_shadow_roots
            )
        return made

    @functools.wraps(write)
    def serialize_tree(node, include_attributes, depth=0):
        text = write(node, include_attributes, depth)
        if not text and node and not node.excluded_by_parent and left_out(node.original_node):
            return "\t" * depth + node.original_node.node_value.strip()
        return text

    DOMTreeSerializer._create_simplified_tree = _create_simplified_tree  # type: ignore[method-assign]
    DOMTreeSerializer.serialize_tree = staticmethod(serialize_tree)  # type: ignore[method-assign]
    setattr(DOMTreeSerializer, _INSTALLED, True)
    return True
