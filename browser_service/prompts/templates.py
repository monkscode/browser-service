"""
Prompt Templates

This module contains reusable prompt fragments and templates used across
workflow and system prompts. These constants help maintain consistency
and make it easier to update common instructions.

Template Variables:
- {url}: Target URL to navigate to
- {user_query}: User's goal or objective
- {elements_str}: Formatted list of elements to find
- {elem_id}: Element identifier (e.g., "elem_1")
- {elem_desc}: Element description
- {elem_action}: Action to perform on element

Usage:
    Import these constants in workflow.py or system.py to build prompts
    with consistent messaging and formatting.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# EXTENDED WORKFLOW TEMPLATES (Extracted from workflow.py for maintainability)
# ═══════════════════════════════════════════════════════════════════════════════

# Only in a plan that names such a step: every other prompt stays as it is.
THEN_STEPS_NOTE = """
"→ then YOU:" is what the test does right after that element's own action. find_unique_locator does NOT
do it. Do it yourself, in that order, after find_unique_locator has found that element and before the
next one, with send_keys (a key), click (the element's [number]) or go_back.
"""
RETURN_NOTE = """
type "..." into it, type "..." into elem_1 again, click elem_1 again: the test goes back to an element whose
action is done, so this repeat is planned. Do it yourself with input (it replaces what the field holds) or
click, with the [number] that element shows now. If that element was not found, leave out this step and
every step after it on the line.
"""
# How often the agent clicks for one "click it again until ...": its own steps in the budget too
# (prompts/workflow.py, until_steps).
UNTIL_CLICKS = 12
UNTIL_NOTE = f"""
"click it again until ...": look at the page after every click. Stop when it shows that text, or after
{UNTIL_CLICKS} clicks, and go on.
"""
UPLOAD_NOTE = """
upload: find_unique_locator gives the page the file itself (a placeholder with that name). Point at the
file field, or at the button, label or drop area in front of it. Never click it: a file dialog opens
that nobody can close.
"""
HOVER_NOTE = """
hover: find_unique_locator leaves the pointer on the element. What opens there (a submenu, a tooltip)
closes when the pointer moves: look for the next element at once, with no click or scroll in between.
"""
SHOWS_NOTE = """
shows "...": the text the test expects there. Use it to tell which element is meant: one description
with two texts is two elements. If the page shows another text there, point at the element all the same;
expected_text stays the text you see.
"""

# Extended Parameters - includes element_index, expected_text, is_collection
CUSTOM_ACTION_PARAMETERS_EXTENDED = """
PARAMETERS OF find_unique_locator:
  • x, y (float, required): the element's centre on the screenshot. While none is attached, your best
    estimate: the element_index decides then.
  • element_id (str, required): its id in the list above, e.g. "elem_1"
  • element_description (str, required): its description in the list above, copied word for word. Words
    like "all", "rows" or "in the row containing" decide what is searched.
  • expected_text (str, optional): the exact text you see on the element, e.g. "Add to Cart"; for a field
    its placeholder or label, for a checkbox or radio button its label.
    PROVIDE THIS whenever the element has visible text, a label, or a placeholder. Leave it out only for
    an icon that has none.
  • element_index (int, optional): the [number] the element ITSELF shows. If it shows one,
    send it: most accurate. Text without its own [number] has none: leave this out, never
    send the line above, a neighbour or a parent. Then x, y must be its centre on the
    screenshot and expected_text its exact text. With neither, the call is refused.
    When you see [49] <td>John</td>, set element_index=49
  • candidate_locator (str, optional): a locator you can read off the element: "id=search-input",
    "data-testid=login-btn" or "name=username"
  • is_collection (bool, optional): true when the element means several at once: all table rows, all
    cells of a column. One control inside ONE row is NOT a collection: leave this out and send
    row_anchor_text.
  • row_anchor_text (str, optional): for a control that every row or item repeats (an Edit, Delete or
    Download icon, a row checkbox, a row link): the text that names the row, taken from the task, exactly
    as the row shows it. Without it the locator may act on the WRONG row.
    Example: "Edit customer 64625" → row_anchor_text="64625". Leave it out for an element that the page
    has once.
  • element_type, framework_hint (optional): the kind of control, and the UI framework it is drawn with
    ("native" = plain HTML), when you are sure. They choose how the element is searched.
"""

# Two calls and their answers, as the agent reads them
EXAMPLE_WORKFLOW_TEMPLATE = """
EXAMPLE, two elements of another task:
  - elem_1: search box (action: input, value: "shoes")
  - elem_2: first product name in the results (action: get_text)
find_unique_locator(element_id="elem_1", element_description="search box", element_index=12,
    x=450, y=320, expected_text="Search for products", candidate_locator="name=q")
  → elem_1 ✅ input performed · validated = [name='q'] · DONE · next: elem_2
find_unique_locator(element_id="elem_2", element_description="first product name in the results",
    x=320, y=450, expected_text="Nike Air Max 270")
  → elem_2 validated = [data-testid='product-title']
"""

# Strict scope rules to prevent over-completion
STRICT_SCOPE_RULES = """
SCOPE:
ELEMENTS TO FIND is the whole task. Take no other element and do no extra step, also not to finish a
form: asked to fill the username, do not also fill the password or click Submit.
"""

# The order, and what each answer of find_unique_locator asks of the agent. The quoted lines are
# _memory_line's (agent/registration.py), the only text browser-use shows after a found element.
SEQUENTIAL_PROCESSING_RULES = """
Process elements IN THE ORDER THEY ARE LISTED, with ONE call of find_unique_locator at a time. An action
can open another page: the next element is then looked for on that page.

WHAT find_unique_locator ANSWERS:
  • "elem_1 ✅ click performed · validated = <locator>": found, and its action is done.
    Do not repeat it, unless its line in the list says so.
  • "elem_1 validated = <locator>": found. No action is performed for get_text or get_attribute.
  • "elem_1 ⚠️ click NOT performed · validated = <locator>": found, but its action failed.
    For check, uncheck, hover and upload do nothing yourself.
    If the page has moved on, the action did happen: do not repeat it.
    FALLBACK REQUIRED for click, submit, input, type and select: do the action yourself BEFORE the next
    element, with the element's own [number] as N:
     • click(index=N)
     • input(index=N, text="...")
     • select_dropdown(index=N, text="...")
    If it shows no number, do not guess one: use any other browser action that can do it. Whether it
    worked or not, go on to the next element: the test performs the step when it runs. Do not call
    find_unique_locator again for this element. Never type a value written as {{NAME}}.
  • Any other answer names no locator: it says why.
"""

EDGE_CASE_HANDLING = """
WHEN A CALL FAILS:
  • NEVER record an element as found: false without having called find_unique_locator for it at least
    once. After a failed call a screenshot of the current page is attached to your NEXT message (when
    available): re-examine the element in it, correct the coordinates, drop a wrong element_index, and
    call again.
  • An element that is not found does not end the task: go on with the elements after it.
"""

# Extended completion criteria: the answer's shape stays last in the prompt
COMPLETION_CRITERIA_EXTENDED = """
COMPLETION:
As soon as every element of the list is found or not found, call done(), success=true only if all were
found, with the locators find_unique_locator gave you:
{"elements_found": [{"element_id": "elem_1", "found": true, "best_locator": "id=search-input"},
{"element_id": "elem_2", "found": false, "error": "not visible on the page"}]}
"""
