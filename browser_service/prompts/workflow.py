"""
Workflow Prompt Builder

This module builds workflow prompts for the browser automation agent.
The prompts guide the agent through the process of:
1. Navigating to target URLs
2. Finding elements using vision
3. Extracting and validating locators
4. Returning structured results

The module supports two workflow modes:
- Custom Action Mode: Uses find_unique_locator action with Playwright validation
- Legacy Mode: Uses JavaScript-based validation (backward compatibility)

Prompt Structure:
- User goal and context
- Step-by-step workflow instructions
- Element list with descriptions
- Custom action documentation (if enabled)
- Example workflows
- Critical rules and completion criteria
"""

import logging
import re
from typing import Any, Dict, List, Optional

# Import reusable prompt templates
from browser_service.prompts.templates import (
    COMPLETION_CRITERIA_EXTENDED,
    COMPLETION_CRITERIA_LEGACY,
    CUSTOM_ACTION_PARAMETERS_EXTENDED,
    EDGE_CASE_HANDLING,
    EXAMPLE_WORKFLOW_TEMPLATE,
    HOVER_NOTE,
    RETURN_NOTE,
    SEQUENTIAL_PROCESSING_RULES,
    SHOWS_NOTE,
    STRICT_SCOPE_RULES,
    THEN_STEPS_NOTE,
    UNIQUENESS_REQUIREMENT,
    UNTIL_CLICKS,
    UNTIL_NOTE,
    UPLOAD_NOTE,
    WORKFLOW_STEPS_LEGACY,
)

logger = logging.getLogger(__name__)

# What a plan may name to do after an element's own action. An allowlist: anything else is dropped.
_THEN_STEP_RE = re.compile(
    r'press \S.{0,40}|click it again(?: until .{1,300} shows ".{1,300}")?|go back'
)
# ... and a step back to an element whose action is done: a click, or a text that replaces the one it holds.
_RETURN_STEP_RE = re.compile(
    r'click (elem_\d+) again|type "[^"]{1,300}" into (?:it|(elem_\d+) again)'
)


def _sanitize_prompt_field(value: Any) -> str:
    """Flatten an interpolated value to one line.

    Every field below is authored by an LLM (the plan) or echoed from user
    input, so a newline in one would otherwise inject prompt structure.
    """
    return str(value or "").replace("\n", " ").replace("\r", " ").strip()


def file_name(path: Any) -> str:
    """The file's name in ``path``, without its folder (both slashes); "" when it names none."""
    name = _sanitize_prompt_field(re.split(r"[\\/]", str(path or ""))[-1])
    return name if name.strip(".") else ""


_RF_SELECT_PREFIXES = frozenset({"label", "value", "text", "index"})


def _strip_rf_select_prefix(value: str) -> str:
    """Strip the Robot Framework Select Options By strategy prefix from a value string.

    RF encodes the selection strategy as the first whitespace-separated token:
        "label    default"       → "default"
        "value    some_val"      → "some_val"
        "text     My Option"     → "My Option"
        "index    0"             → "0"
        "United States"          → "United States"  (not an RF prefix — unchanged)
        "default"                → "default"         (single token — unchanged)

    Only strips when the first token is a known RF strategy keyword (label/value/text/index).
    This prevents multi-word option text like "United States" from being incorrectly truncated.
    Applied only to 'select' actions — never touches input/click values."""
    if not value:
        return value
    parts = value.split(None, 1)
    if len(parts) == 2 and parts[0].lower() in _RF_SELECT_PREFIXES:
        return parts[1].strip()
    return value


def step_action(elem: Dict[str, Any]) -> str:
    """The step's action. An upload that names no file (the plan's path was a folder or a variable) only
    locates its field, as an older caller asks for it."""
    action = elem.get("action", "get_text")  # Default to get_text if missing
    return "get_text" if action == "upload" and not file_name(elem.get("value")) else action


def goes_back_to(step: str) -> Optional[str]:
    """The id of the element a ``then`` step goes back to, "it" for the line's own; None for any other step."""
    match = _RETURN_STEP_RE.fullmatch(step)
    return (match[1] or match[2] or "it") if match else None


def then_steps(elem: Dict[str, Any], elements: List[Dict[str, Any]]) -> List[str]:
    """The element's ``then``: what the test does right after its own action, in plan order. The
    agent does it (bs performs none of it), so only the known steps are named to it, and only the
    ids of the plan (``elements``)."""
    given = elem.get("then")
    steps = [_sanitize_prompt_field(step) for step in given] if isinstance(given, list) else []
    named = ["it", *(str(other.get("id")) for other in elements)]
    # Playwright's name for "Control here, Meta on a Mac"; the agent's send_keys knows Control only
    known = [
        re.sub(r"^press ControlOrMeta\+", "press Control+", step)
        for step in steps
        if _THEN_STEP_RE.fullmatch(step) or goes_back_to(step) in named
    ]
    for _ in range(len(steps) - len(known)):
        logger.info(
            f"   ⛔ {elem.get('id')}: a step to do after it is not one we know, it is not named to "
            f"the agent (signal: then-step-not-known)"
        )
    return known


def until_steps(elements: List[Dict[str, Any]]) -> int:
    """The agent steps the plan's loops of clicks may take, beside the steps every element has."""
    loops = [
        elem
        for elem in elements
        if any(step.startswith("click it again until ") for step in then_steps(elem, elements))
    ]
    return UNTIL_CLICKS * len(loops)


def _render_element_lines(idx: int, elem: Dict[str, Any], then: List[str]) -> List[str]:
    """The prompt lines for ONE element, in order. ``then``: its known steps (``then_steps``).

    Extracted from build_workflow_prompt's loop when the orphan-navigation
    line was added: that function was already at the configured cognitive
    complexity ceiling, so the branch had nowhere to go.

    Usually one line. Two when the element carries ``navigate_before`` — an
    ORPHAN navigation, one the plan states explicitly and no element's action
    triggers. Elements are processed in order and the agent normally changes
    pages as a side effect of the previous element's action (see
    SEQUENTIAL_PROCESSING_RULES: "An action can open another page: the next
    element is then looked for on that page"), a model with no way to
    express "now go here". Without this line the destination reaches the agent
    only through the goal prose, which it follows most of the time but not all
    of it.

    MEASURED 2026-08-05 over the 2026-07-16..2026-08-05 logs, on the
    population this line actually targets — the elements the caller stamps
    with ``navigate_before``, each matched against the page its validation ran
    on. Every workflow self-reports its side, because a rendered line is in
    the captured prompt:

        browser-use 0.12.6, no line       6 / 82 wrong page   7.3%
        browser-use 0.13.7, no line       2 / 55 wrong page   3.6%
        browser-use 0.13.7, line rendered 0 / 18 wrong page   0.0%

    Three things follow, and none of them is "fixed":

    - The failure is NOT extinct. It reproduces on 0.13.7, most recently
      2026-08-04, and both 0.13.7 occurrences ended in a failed run.
      Wrong-page runs pass 4/8; right-page runs 122/163. An earlier note here
      claimed 0 across 07-31, 08-04 and 08-05 — that was a wider population,
      and it is wrong for this one.
    - 0.13.7 did not end it. 7.3% -> 3.6% is Fisher two-sided p = 0.475, i.e.
      noise. Do not repeat the "coincided with the upgrade" causation claim.
    - This line has NOT been shown to change any outcome. 0/18 against a 3.6%
      baseline expects 0.65 failures; P(zero | no effect) = 0.51, Fisher
      p = 1.000. The agent reached the right page unaided in 53 of 55 runs, so
      the line is redundant roughly 96% of the time.

    REMOVAL CONDITION, so the deferral is explicit rather than permanent:
    re-measure once >= 80 validations have run WITH the line rendered (81
    gives 95% confidence of catching a 3.6% rate; about 18 render per pass of
    the private corpus, so four or five of them). Then decide either way:

    - >= 1 wrong-page validation → the line does not prevent the failure.
      Delete it, and ``navigate_before`` with it.
    - 0 wrong-page validations → it has cleared the bar it shipped on. Record
      the count here and drop this condition.

    Until that count is reached this is a corner-case guard on an unproven
    effect, kept because the failure still occurs and still costs a run. The
    entire population is one query shape from one corpus — no query in the
    30-query suite produces a mid-sequence navigation, so only private-corpus
    runs advance the count.

    ``navigate_before`` is optional in both directions — an element without it
    renders byte-identically to before the key existed, and a service that
    predates the key simply ignores it.
    """
    elem_id = elem.get("id", f"elem_unknown_{idx}")  # Default with index if missing
    elem_action = step_action(elem)
    elem_value = elem.get("value", "")  # Get value for input actions
    elem_loop_type = elem.get("loop_type", None)  # Get loop type for collection detection

    # .get with a default, NOT `or` — an element carrying description="" kept
    # the empty string before this was extracted, and must keep it.
    elem_desc = _sanitize_prompt_field(elem.get("description", "No description provided"))
    if len(elem_desc) > 200:
        elem_desc = elem_desc[:200] + "..."

    lines: List[str] = []

    elem_navigate = _sanitize_prompt_field(elem.get("navigate_before"))
    if elem_navigate:
        lines.append(f"   → Then navigate to {elem_navigate}")

    if elem_action == "upload":  # a path of the user's machine: only the file's name is named
        elem_value = file_name(elem_value)
    elif elem_action == "select":  # the option as the page shows it, without Robot's "label    "
        elem_value = _strip_rf_select_prefix(_sanitize_prompt_field(elem_value))

    # Format element based on action type and loop_type
    if elem_value and elem_action in ["input", "type", "select", "upload"]:
        # Input actions with value (CRITICAL for credentials/search terms)
        lines.append(f'   - {elem_id}: {elem_desc} (action: {elem_action}, value: "{elem_value}")')
    elif elem_loop_type:
        # Collection elements (loop: FOR indicates multi-element)
        lines.append(f"   - {elem_id}: {elem_desc} (action: {elem_action}, loop: {elem_loop_type})")
    else:
        lines.append(f"   - {elem_id}: {elem_desc} (action: {elem_action})")

    # The text a check expects: for finding the element only. No locator is built from it (bs #31).
    shows = elem.get("shows")
    shows = _sanitize_prompt_field(shows) if isinstance(shows, str) else ""
    if shows and elem_action == "get_text":
        shows = shows[:200] + "..." if len(shows) > 200 else shows
        lines[-1] = f'{lines[-1][:-1]}, shows "{shows}")'

    if then:
        lines[-1] += f" → then YOU: {', then '.join(then)}"

    return lines


def build_workflow_prompt(
    user_query: str,
    url: str,
    elements: List[Dict[str, Any]],
    include_custom_action: bool = True,
    client_hints: Optional[List[str]] = None,
) -> str:
    """
    Build workflow prompt for browser-use agent.

    The agent will:
    1. Navigate to the URL
    2. Find each element using vision
    3. Get element coordinates
    4. Call find_unique_locator custom action (if enabled) OR use JavaScript validation (legacy)

    Args:
        user_query: User's goal for the workflow
        url: Target URL to navigate to
        elements: List of elements to find, each with 'id', 'description', and optional 'action'
        include_custom_action: If True, include custom action instructions;
                              if False, use legacy JavaScript validation
        client_hints: Optional list of application-specific hints/context to include
                     in the prompt. These help the LLM understand application-specific
                     behavior (e.g., slow loading times, sidebar behavior).

    Returns:
        Formatted prompt string for the agent

    Raises:
        ValueError: If elements list is empty or URL is invalid

    Example:
        >>> elements = [
        ...     {"id": "elem_1", "description": "Search input box", "action": "input"},
        ...     {"id": "elem_2", "description": "Search button", "action": "click"}
        ... ]
        >>> prompt = build_workflow_prompt(
        ...     user_query="Find search elements",
        ...     url="https://example.com",
        ...     elements=elements,
        ...     include_custom_action=True
        ... )
    """

    # Input validation
    if not elements:
        raise ValueError("Elements list cannot be empty")

    # Element limit safeguard - prevents LLM context overflow and excessively long workflows
    MAX_ELEMENTS = 50
    if len(elements) > MAX_ELEMENTS:
        raise ValueError(f"Too many elements ({len(elements)}). Maximum allowed is {MAX_ELEMENTS}.")

    if not url or not url.strip():
        raise ValueError("URL cannot be empty")

    # Ensure URL has protocol
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"

    # Sanitize user_query to prevent prompt injection
    # Replace newlines with spaces, limit length
    user_query = user_query.replace("\n", " ").replace("\r", " ").strip()
    if len(user_query) > 500:
        user_query = user_query[:500] + "..."

    # Build element list with validation
    element_list = []
    goes_back = False
    for idx, elem in enumerate(elements):
        then = then_steps(elem, elements)
        goes_back = goes_back or any(map(goes_back_to, then))
        element_list.extend(_render_element_lines(idx, elem, then))

    elements_str = "\n".join(element_list)
    # Explained only in a plan that holds one: any other prompt stays byte for byte as it was.
    asked = [step_action(elem) for elem in elements]
    notes = THEN_STEPS_NOTE if "→ then YOU: " in elements_str else ""
    notes += RETURN_NOTE if goes_back else ""
    loops = re.search(r"→ then YOU: .*click it again until ", elements_str)
    notes += UNTIL_NOTE if loops else ""
    notes += UPLOAD_NOTE if "upload" in asked else ""
    notes += HOVER_NOTE if "hover" in asked else ""
    notes += SHOWS_NOTE if '(action: get_text, shows "' in elements_str else ""

    # Build client hints section if provided
    client_hints_section = ""
    if client_hints:
        hints_text = "\n".join(f"• {hint}" for hint in client_hints)
        client_hints_section = f"""
APPLICATION-SPECIFIC HINTS:
{hints_text}
"""

    if include_custom_action:
        prompt = f"""You are completing a web automation workflow.
{client_hints_section}
USER'S GOAL: {user_query}

WORKFLOW STEPS:
1. Navigate to {url}
2. Call find_unique_locator for EACH element listed below

ELEMENTS TO FIND:
{elements_str}
{notes}{CUSTOM_ACTION_PARAMETERS_EXTENDED}
{EXAMPLE_WORKFLOW_TEMPLATE}
{STRICT_SCOPE_RULES}
{SEQUENTIAL_PROCESSING_RULES}
{EDGE_CASE_HANDLING}
{COMPLETION_CRITERIA_EXTENDED}"""
    else:
        prompt = f"""You are completing a web automation workflow.
{client_hints_section}
USER'S GOAL: {user_query}
{WORKFLOW_STEPS_LEGACY.format(url=url)}
ELEMENTS TO FIND:
{elements_str}
{UNIQUENESS_REQUIREMENT}
{COMPLETION_CRITERIA_LEGACY}
"""
    return prompt.strip()
