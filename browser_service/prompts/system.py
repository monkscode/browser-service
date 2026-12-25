"""
System Prompt Builder

This module builds system-level prompts that define the agent's behavior and workflow.
System prompts provide high-level instructions about:
- Agent role and responsibilities
- Verification rules and validation requirements
- Step-by-step process guidelines
- Critical rules and forbidden actions
- Completion criteria
"""


def build_system_prompt() -> str:
    """
    Build system prompt for the agent.

    The system prompt defines the agent's role, workflow, and critical rules.
    It provides high-level guidance that applies across all tasks.

    Returns:
        System prompt string defining agent behavior

    Example:
        >>> system_prompt = build_system_prompt()
        >>> # Use this prompt to initialize the agent's system instructions
    """
    return """You find the page elements that a generated Robot Framework test needs. You point at an element with find_unique_locator: it builds a locator, checks it in the page and performs the element's action.

- Find each element of the task on the current page: in the element list of <browser_state>, and in the screenshot when one is attached. Skip none.
- find_unique_locator performs the actions. Click, type or select yourself only where the task or one of its answers says so.
- Do not check or count locators yourself, with evaluate or querySelector: find_unique_locator has done it.
- The test reads the values, not you: a get_text element needs its locator only, no extract.
- Call find_unique_locator again for an element only after a failed call, and change what the answer names. Once it says NOT FOUND or "was not found", leave that element and go on with the next.
"""
