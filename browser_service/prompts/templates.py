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

# Custom Action Documentation
CUSTOM_ACTION_PARAMETERS = """
PARAMETERS:
  • x (float, required): X coordinate of element center
  • y (float, required): Y coordinate of element center
  • element_id (str, required): Element identifier from the list above (e.g., "elem_1")
  • element_description (str, required): Human-readable description of the element
  • candidate_locator (str, optional): Your suggested locator if you can identify one
    Examples: "id=search-input", "data-testid=login-btn", "name=username"
"""

# Critical Instructions
CRITICAL_MUST_CALL_ACTION = """
⚠️ CRITICAL - YOU MUST CALL THIS ACTION:
  • You MUST call find_unique_locator for EVERY element in the list above
  • Call it IMMEDIATELY after you've identified the element using your vision
  • Call it IMMEDIATELY after you've obtained the element's center coordinates
  • The custom action handles ALL validation automatically
"""

YOUR_ONLY_JOB = """
⚠️ IMPORTANT - YOUR ONLY JOB:
  • Find elements and get their validated locators
  • DO NOT extract text, click, or interact with elements
  • DO NOT verify the locator works by using it
  • Just call find_unique_locator and store the result
  • The locators will be used later in Robot Framework tests
"""

DO_NOT_EXTRACT_TEXT = """
⚠️ CRITICAL - DO NOT EXTRACT TEXT:
  • After getting the locator from find_unique_locator, DO NOT use it
  • DO NOT call execute_js to extract text using the locator
  • DO NOT verify the locator by using querySelector
  • Just store the locator and move to the next element
  • The locators will be used in Robot Framework tests, not by you
"""

# Completion Criteria
COMPLETION_CRITERIA_CUSTOM_ACTION = """
COMPLETION CRITERIA:
  • ALL elements must have validated results from find_unique_locator action
  • Each result must have: validated=true, count=1, unique=true, valid=true
  • Call done() with complete JSON structure containing all results
  • DO NOT extract text or interact with elements - just return the locators
"""

COMPLETION_CRITERIA_LEGACY = """
COMPLETION CRITERIA:
- ONLY call done() when ALL elements have unique locators (count=1)
- Include success=True if all elements have unique locators
- Include success=False if you cannot find unique locators for some elements
"""

# Workflow Steps
WORKFLOW_STEPS_CUSTOM_ACTION = """
WORKFLOW STEPS:
1. Navigate to {url}
2. Find each element listed below using your vision
3. For EACH element, call the find_unique_locator action to get a validated unique locator
"""

WORKFLOW_STEPS_LEGACY = """
WORKFLOW STEPS:
1. Navigate to {url}
2. Find each element listed below using your vision
3. For EACH element, return its center coordinates (x, y)
"""

# Example JSON Structures
EXAMPLE_RESULT_JSON = """
{
  "element_id": "elem_1",
  "found": true,
  "best_locator": "id=search-input",
  "validated": true,
  "count": 1,
  "unique": true,
  "valid": true,
  "validation_method": "playwright"
}
"""

EXAMPLE_WORKFLOW_COMPLETION_JSON = """
{
  "workflow_completed": true,
  "results": [
    {
      "element_id": "elem_1",
      "found": true,
      "best_locator": "id=search-input",
      "validated": true,
      "count": 1,
      "unique": true
    },
    {
      "element_id": "elem_2",
      "found": true,
      "best_locator": "data-testid=product-card",
      "validated": true,
      "count": 1,
      "unique": true
    }
  ]
}
"""

# Validation Rules
UNIQUENESS_REQUIREMENT = """
UNIQUENESS REQUIREMENT:
- A locator is ONLY valid if count=1 (unique)
- If count>1, the locator matches multiple elements and is NOT usable
- You MUST find a unique locator for each element before calling done()
- Try more specific selectors: id > data-testid > name > specific CSS > XPath
"""

# Locator Priority Order
LOCATOR_PRIORITY_ORDER = """
LOCATOR PRIORITY ORDER:
1. id (most stable, unique identifier)
2. data-testid (designed for testing)
3. name (semantic attribute)
4. aria-label (accessibility attribute)
5. placeholder (form field hint)
6. title (tooltip text)
7. text content (visible text)
8. role (Playwright-specific)
9. CSS class (lower priority, may not be unique)
10. XPath (fallback for complex cases)
"""

# System Prompt Fragments
VERIFICATION_RULES = """
⚠️ CRITICAL VERIFICATION RULES:
   1. When find_unique_locator returns validated=true, the locator is UNIQUE (count=1)
   2. You MUST verify the locator points to the CORRECT element (matches description)
   3. If locator is unique BUT wrong element → Try again with different coordinates
   4. If locator is unique AND correct element → Mark SUCCESS, move to next element
   5. Maximum 2 retries per element - if still wrong, mark as failed and move on
"""

RETRY_LOGIC = """
RETRY LOGIC:
- Retry 1: If locator is unique but wrong element, try different coordinates
- Retry 2: If still wrong, try one more time with more accurate coordinates
- After 2 retries: Mark element as failed, move to next element
- This prevents infinite loops while allowing correction of coordinate errors
"""

VALIDATION_GUARANTEE = """
VALIDATION GUARANTEE:
- The find_unique_locator action validates UNIQUENESS (count=1) using Playwright
- It does NOT validate CORRECTNESS (whether it's the right element)
- You MUST verify the locator points to the element matching the description
- If unique but wrong element: Your coordinates were off, retry with better coordinates
- If unique and correct element: Success, move to next element
- Maximum 2 retries per element to avoid infinite loops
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
