"""
Elements whose value is never read back (NLRF #131 Part 2, owner decision D8).

An element hides its value when it is ``<input type=password>`` (browser-use's own
serializer never shows a password value) or is, or is INSIDE, an element carrying bs's mark
attribute, which ``_do_interaction`` sets on a step's field right before typing an org secret
into it (a rich-text editor keeps what was typed in child elements, D14). Only the mark is
inherited, and only downwards. A box around a marked field keeps its attributes, but its text is
not read either: it would show what was typed (HIDES_TEXT_JS, ``holds_secret``).
Every bs reader of an element's text then skips the value, so a re-located field reports
its aria-label / title / placeholder / alt -- never what was typed. React controlled inputs
copy typed text into the ``value`` attribute, which browser-use's
``get_meaningful_text_for_llm`` reads first; a React textarea and a contenteditable keep it as
CHILD text, so child text is never a fallback either (D12).

Referenced by: agent/actions.py, agent/element_verifier.py, agent/record_tier.py,
    agent/registration.py, locators/click_target.py, locators/handlers/dropdown.py,
    locators/pointed_address.py, locators/pointed_identity.py, locators/read_target.py,
    locators/smart_locator.py
Depends on: nothing
"""

# No ``data-`` prefix on purpose: read_target.py turns any data-* attribute NAME into a token.
SECRET_MARK = "nlrf-secret"


# The JS twin of node_hides_value: a function expression of one element, called as (HIDES_VALUE_JS)(x).
# shortcut: closest() does not cross a shadow root, so text inside a marked host's shadow root is
# not covered; upgrade if a secret is ever typed into such an editor.
HIDES_VALUE_JS = (
    "(el => String(el.type || '').toLowerCase() === 'password' || !!el.closest('["
    + SECRET_MARK
    + "]'))"
)

# Called the same way: the element's TEXT would show a hidden value, its own or that of a marked field inside
# it. A marked <input> is no such field: its value is no part of the text around it.
HIDES_TEXT_JS = (
    "(el => " + HIDES_VALUE_JS + "(el) || !!el.querySelector('[" + SECRET_MARK + "]:not(input)'))"
)


def hides_value(attrs: dict | None) -> bool:
    """True for a password input or a field carrying the secret mark."""
    if not attrs:
        return False
    return str(attrs.get("type", "")).lower() == "password" or SECRET_MARK in attrs


def node_text(node) -> str:
    """browser-use's order WITHOUT ``value`` and WITHOUT child text; always a str.

    Called only for a node whose value or child text may hold what was typed."""
    attrs = getattr(node, "attributes", None) or {}
    for name in ("aria-label", "title", "placeholder", "alt"):
        if attrs.get(name):
            return str(attrs[name]).strip()
    return ""


def holds_secret(node) -> bool:
    """True when the text browser-use reads of the node would show what was typed: a marked element is
    inside it, along the same walk (child nodes, no shadow root, no frame). Twin of HIDES_TEXT_JS."""
    children = getattr(node, "children_nodes", None)
    return isinstance(children, list) and any(
        (SECRET_MARK in (c.attributes or {}) and c.node_name.lower() != "input") or holds_secret(c)
        for c in children
    )


def node_hides_value(node) -> bool:
    """True when the node hides its value, or sits inside a node carrying the secret mark."""
    if hides_value(getattr(node, "attributes", None)):
        return True
    parent = getattr(node, "parent_node", None)
    while parent is not None:
        attrs = getattr(parent, "attributes", None)
        if not isinstance(attrs, dict):  # not a real DOM node (a MagicMock invents parents forever)
            return False
        if SECRET_MARK in attrs:
            return True
        parent = getattr(parent, "parent_node", None)
    return False
