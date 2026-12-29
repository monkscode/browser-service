"""One module reads browser-use's live session: no other file names what it keeps there."""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "browser_service"
LINK = "browser/browser_use_link.py"

SESSION_NAMES = {
    "_cached_selector_map",
    "_cdp_client_root",
    "_closed_popup_messages",
    "_dom_watchdog",
    "_local_browser_watchdog",
    "_original_viewport_size",
    "agent_focus_target_id",
    "cdp_client",
    "event_bus",
    "get_current_page_url",
    "get_element_by_index",
    "get_or_create_cdp_session",
    "get_selector_map",
    "is_cdp_connected",
    "session_manager",
}

# Each is one place for one thing; the link's docstring says which.
IMPORTS = {
    LINK: {"browser_use.browser.events"},
    "agent/element_verifier.py": {"browser_use.llm.messages"},
    "agent/openrouter_client.py": {"browser_use.llm.openrouter.chat"},
    "agent/page_list.py": {
        "browser_use.dom.serializer.serializer",
        "browser_use.dom.views",
        "browser_use.tools",
    },
    "agent/real_click.py": {"browser_use.browser.watchdogs.default_action_watchdog"},
    "agent/registration.py": {"browser_use.agent.views", "browser_use.tools.service"},
    "browser/extensions.py": {"browser_use.browser.profile"},
    "browser/session.py": {"browser_use.browser.session"},
    "tasks/workflow.py": {"browser_use", "browser_use.browser.session", "browser_use.llm.google"},
}


def _trees():
    for path in PACKAGE.rglob("*.py"):
        yield path.relative_to(PACKAGE).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def test_browser_use_is_imported_only_where_listed():
    found: dict[str, set[str]] = {}
    for name, tree in _trees():
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            for module in modules:
                if module.split(".")[0] == "browser_use":
                    found.setdefault(name, set()).add(module)
    assert found == IMPORTS


def _private_of_a_session(node) -> bool:
    if isinstance(node, ast.Attribute):
        owner, name = node.value, node.attr
    elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "getattr":
        owner, name = node.args[0], getattr(node.args[1], "value", None)
    else:
        return False
    return (
        isinstance(name, str)
        and name.startswith("_")
        and isinstance(owner, ast.Name)
        and owner.id.endswith("session")
    )


@pytest.mark.parametrize(
    "code, private",
    [
        ("browser_session._new", True),
        ("getattr(browser_session, '_new', None)", True),
        ("getattr(browser_session, 'cdp_url', None)", False),
        ("getattr(browser_session, name)", False),
        ("getattr(agent, '_new')", False),
    ],
)
def test_a_private_name_is_seen_in_both_forms(code, private):
    assert _private_of_a_session(ast.parse(code, mode="eval").body) is private


def test_the_session_is_read_only_in_the_link():
    """As ``session.name`` and as ``getattr(session, "name")``; a private name also when it is not listed."""
    found = {
        (name, node.lineno)
        for name, tree in _trees()
        for node in ast.walk(tree)
        if name != LINK
        and (
            (isinstance(node, ast.Attribute) and node.attr in SESSION_NAMES)
            or (isinstance(node, ast.Constant) and node.value in SESSION_NAMES)
            or _private_of_a_session(node)
        )
    }
    assert found == set()
