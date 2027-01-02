"""
Did a typed or clicked step take? Read from the element, never believed.

Playwright's ``fill()`` refuses some elements: a date field takes YYYY-MM-DD only, a <select> and a self-made dropdown take
no text. The weaker ways of typing behind it (browser-use's keys, a script) raise nothing there, and a click on a <select>
chooses nothing. All of these were told as done, and the run saved a record with an empty date or the wrong option
(1 Jan 2027: 26 typing steps and 6 clicks in the logs of 2,195 runs).

Referenced by: agent/registration.py, agent/held_steps.py
Depends on: locators/hidden_value.py
"""

import re
from datetime import datetime

from browser_service.locators.hidden_value import HIDES_TEXT_JS, HIDES_VALUE_JS

# What a field that refuses free text takes, by its type.
TAKES = {
    "date": "it is a date field, it takes YYYY-MM-DD",
    "time": "it is a time field, it takes HH:MM (24 hours)",
    "datetime-local": "it is a date and time field, it takes YYYY-MM-DDTHH:MM",
    "month": "it is a month field, it takes YYYY-MM",
    "week": "it is a week field, it takes YYYY-Www",
    "number": "it is a number field, it takes digits only",
    "color": "it is a colour field, it takes #rrggbb",
}

_WORD_DATES = ("%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y")
_MOST_LABELS = 15

# The field a step's element stands for (its own, a label's, the only text field inside it) and what it shows. The text
# of an element that is no field leaves out the list that lies open in it. ``typable``: text can be typed there. ``presses``: a
# button or link that does not say it opens a list: a click on it may do anything. ``around``: the text of an element
# that only holds the field (a code editor).
FIELD_JS = f"""(el) => {{
    const TEXTS = 'textarea, input:not([type=checkbox], [type=radio], [type=hidden], [type=submit], [type=button])';
    let f = (el.localName === 'label' && el.control) || el;
    if (!f.matches('input, textarea, select') && !f.isContentEditable) {{
        const inner = f.querySelectorAll(TEXTS);
        if (inner.length === 1) f = inner[0];
    }}
    const list = f.localName === 'select', field = list || f.matches('input, textarea');
    const text = (n) => n.nodeType === 3 ? n.data : n.nodeType !== 1 || !n.checkVisibility()
        || n !== f && (n.matches('[role=listbox], [role=menu]') || ['absolute', 'fixed'].includes(getComputedStyle(n).position))
        ? '' : [...n.childNodes].map(text).join(getComputedStyle(n).display === 'inline' ? '' : ' ');
    const shown = list ? [...f.selectedOptions].map((o) => o.label).join(' ') : field ? f.value : text(f);
    return {{
        field, list,
        type: f.localName === 'input' ? f.type : '',
        presses: f.matches('button, a[href], [role=button], [role=link]')
            && !f.matches('[aria-haspopup], [aria-expanded], [role=combobox]'),
        typable: f.isContentEditable || field && !list || !!f.querySelector(TEXTS),
        shown: shown.replace(/\\s+/g, ' ').trim(),
        label: shown.replace(/[ \\t\\n\\r\\f]+/g, ' ').replace(/^ | $/g, ''),  // a no-break space stays: the test picks by the exact label
        around: f === el ? '' : el.innerText || '',
        hides: {HIDES_TEXT_JS}(f) || {HIDES_VALUE_JS}(f),
        labels: list ? [...f.options].map((o) => o.label.replace(/\\s+/g, ' ').trim()).filter(Boolean) : [],
    }};
}}"""


def _flat(text: str) -> str:
    return " ".join(text.split()).lower()


def _stands_in(words: str, text: str) -> bool:
    return bool(words) and re.search(rf"(?<!\w){re.escape(words)}(?!\w)", text) is not None


def iso_date(text: str) -> str:
    """ "4 January 2027", "Jan 4th, 2027" as 2027-01-04. "" for any other text, 04/01/2027 too: never a guess."""
    words = " ".join(re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", text.replace(",", " ")).split())
    for form in _WORD_DATES:
        try:
            return datetime.strptime(words, form).date().isoformat()
        except ValueError:
            pass
    return ""


def holds(state: dict, value: str) -> bool:
    """Does the element show ``value``? A field as its whole value, any other element somewhere in its text."""
    shown, wanted = _flat(state["shown"]), _flat(value)
    if state["field"]:
        return bool(shown and wanted) and shown in (
            wanted,
            iso_date(value) if state["type"] == "date" else wanted,
        )
    return _stands_in(wanted, shown)


def swapped(state: dict, value: str) -> bool:
    """Does the element show another value than the request's? A list that offers ``value``, or options that hold it,
    shows another option; a date field shows another day or year than ``value`` names ("31 February 2027" is not the
    28th). More than three numbers, or "20270318", are not taken apart."""
    if state["list"]:
        labels, wanted = [*map(_flat, state["labels"])], _flat(value)
        fits = [o for o in labels if o == wanted] or [o for o in labels if _stands_in(wanted, o)]
        return bool(fits) and _flat(state["shown"]) not in fits
    said = [int(n) for n in re.findall(r"\d+", value)]
    shown = {int(n) for n in re.findall(r"\d+", state["shown"])}
    plain = len(said) <= 3 and 999 < max(said, default=0) < 10_000
    return state["type"] == "date" and plain and not set(said) <= shown


def not_taken(before: dict | None, now: dict | None, value: str) -> str:
    """Why typing ``value`` did not take, "" when it did or nobody can tell. A field may show it in its own way (a mask),
    but not be empty or as it was; an element that is no field must show the text itself."""
    if now is None or holds(now, value):
        return ""
    if now["field"] and now["shown"] and (before is None or now["shown"] != before["shown"]):
        return ""
    return TAKES.get(now["type"]) or "the element does not show the text"


def named_option(state: dict, description: str) -> str:
    """The option of the list that the step's words name ("4 stars radio button" and the option "4"), "" for none."""
    said = _flat(description)
    return max((o for o in state["labels"] if _stands_in(_flat(o), said)), key=len, default="")


def offers(state: dict) -> str:
    """The options of a list, for the agent."""
    labels = state["labels"]
    return ", ".join(labels[:_MOST_LABELS]) + (", ..." if len(labels) > _MOST_LABELS else "")


def not_chosen(state: dict | None, description: str) -> str:
    """Why a click on this element did nothing: it is a <select>, and the option the step names is not the chosen one.
    "" for any other element."""
    if state is None or not state["list"]:
        return ""
    named = named_option(state, description)
    if named and _flat(named) == _flat(state["shown"]):
        return ""
    if named:
        return f"a click on a list chooses nothing, choose '{named}' with select_dropdown"
    return (
        "a click on a list chooses nothing. If the step means one of its options, choose that one with select_dropdown "
        f"(it offers: {offers(state)}); if it only opens the list, click it yourself"
    )
