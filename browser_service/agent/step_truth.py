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
from collections import Counter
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

_MONTHS = (
    "january february march april may june july august september october november december".split()
)
_MONTH = re.compile(rf"\b({'|'.join(rf'{m}|{m[:3]}' for m in _MONTHS)}|sept)\b", re.I)
# "9 am", "12:15 p.m.", "21:00:00", "11 o'clock"; a bare number is no time
_CLOCK = re.compile(
    r"(?<![\d:.])(\d{1,2})(?:(?::|\.(?=\d\d\s*[ap]\.?m\b))(\d\d)(?::\d\d)?\s*(?:([ap])\.?m\b\.?)?"
    r"|\s*(?:([ap])\.?m\b\.?|o.clock))",
    re.I,
)
# one number, at most a sign of money, a short unit or its like around it
_NUMBER = re.compile(
    r"(?:[^\W\d_]{1,3}\b|[^\w+-])*([+-]?)[^\w]?(\d+(?:[.,' \u00a0\u202f]\d+)*)\W*(?:[^\W\d_]{1,3})?\W*"
)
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


def _clock(text: str) -> tuple[int | None, str]:
    """The first time of day in ``text`` in minutes (None for none), and the text without it."""
    found = _CLOCK.search(text)
    if not found:
        return None, text
    hour, half = int(found[1]), (found[3] or found[4] or "").lower()
    hour = hour % 12 + 12 * (half == "p") if half else hour
    return hour * 60 + int(found[2] or 0), f"{text[: found.start()]} {text[found.end() :]}"


def _date_parts(text: str) -> Counter:
    """The numbers of a date, an English month as its number; 01/01/2027 holds the 1 twice."""
    month = _MONTH.search(text)
    named = [[m[:3] for m in _MONTHS].index(month[1].lower()[:3]) + 1] if month else []
    return Counter([*map(int, re.findall(r"\d+", text)), *named])


def _short(parts: Counter) -> Counter:
    """The same with a year of two digits."""
    return Counter(n % 100 if 999 < n < 10_000 else n for n in parts.elements())


def _names_a_date(parts: Counter, text: str) -> bool:
    """A year and a month, with or without a day: 415-212-2027 is a phone number."""
    *rest, year = sorted(parts.elements()) or [0]
    small = len(rest) in (1, 2) and 0 < rest[0] < 13 and rest[-1] < 32
    return len(re.findall(r"\d+", text)) <= 3 and small and 999 < year < 10_000


def _known_day(text: str) -> str:
    """The day that ``text`` names so that nobody can read it in two ways, as 2027-01-04, "" for none."""
    iso = re.search(r"(?<!\d)\d{4}-(?:0[1-9]|1[0-2])-\d\d(?!\d)", text)
    return iso[0] if iso else iso_date(re.sub(r"^\W*[a-z]+day\b|\(.*?\)", "", text, flags=re.I))


def _numbers(text: str) -> set[float]:
    """What ``text`` can mean as one number: "1,500" is 1500 or 1.5, "12,50 €" is 12.5; empty when it is none."""
    found = _NUMBER.fullmatch(text.strip())
    if not found or _MONTH.search(text):
        return set()
    parts, marks = re.split(r"\D", found[2]), re.findall(r"\D", found[2])
    sign = -1 if found[1] == "-" else 1

    def grouped(groups, between):
        return len(set(between)) < 2 and (
            not between or len(groups[0]) < 4 and all(len(g) == 3 for g in groups[1:])
        )

    can = {float("".join(parts))} if grouped(parts, marks) else set()
    if (
        marks
        and marks[-1] in ".,"
        and marks[-1] not in marks[:-1]
        and grouped(parts[:-1], marks[:-1])
    ):
        can.add(float(f"{''.join(parts[:-1])}.{parts[-1]}"))
    return {sign * n for n in can}


def untold(value: str, kind: str) -> bool:
    """Can nobody tell what the field must show for ``value``: a colour by its name, "today", "two"?"""
    return (
        kind == "color" or kind in TAKES and not (re.search(r"\d", value) or _MONTH.search(value))
    )


def same_value(text: str, value: str, kind: str = "") -> bool:
    """Is ``text`` the request's ``value`` in another form: a number, a time, a date written in another way, the marks of
    a mask, more words around it? ``kind``: the field's type. What nobody can tell, a colour by its name, counts as the same."""
    if untold(value, kind):
        return True
    (at, day), (at_shown, day_shown) = _clock(value), _clock(re.sub(r"(?<=\d)T(?=\d)", " ", text))
    parts, parts_shown = _date_parts(day), _date_parts(day_shown)
    # it shows no time and always the whole year: "18/03/27", "25 December"
    if kind in ("date", "month", "week"):
        # the 27 of "27 March" is its day, not the year 2027
        cut = kind == "month" or parts.total() > 2
        if parts <= parts_shown or cut and _short(parts) <= _short(parts_shown):
            return True
    if kind == "number":  # it shows no unit: "3 items"
        value = re.sub(r"[^\W\d_]{4,}", "", value)
    wanted, shown = _numbers(value), _numbers(text)
    if at is None and wanted and shown:  # before the dates: "$1250.00" holds 1250 and 0
        return bool(wanted & shown)
    # one number on the page is no date: 555-123-4567 as 5551234567
    if _names_a_date(parts, day) and (at is not None or parts_shown.total() > 1):
        known, shown_day = _known_day(day), _known_day(day_shown)
        fits = parts <= parts_shown or _short(parts) <= parts_shown
        # a field may show both ends of a range
        fits = known == shown_day or known in day_shown if known and shown_day else fits
        return fits and (at is None or at == at_shown)
    if at is not None:
        return at == at_shown
    if _stands_in(_flat(value), _flat(text)):
        return True
    plain, plain_shown = (re.sub(r"[\W_]+", "", t).lower() for t in (value, text))
    return bool(plain) and plain == plain_shown


def best_option(text: str, others: list[str], value: str) -> bool:
    """Is the option ``text`` of a self-made list the one ``value`` means? It shares a word with it, and no other option as
    many: "Pune (IN)" for "Pune, India", not "Mumbai"."""
    # shortcut: one shared word is enough ("Mumbai, India" when no Pune is offered), stricter when a real run picks such a one
    words = set(re.findall(r"\w+", _flat(value)))

    def shares(option: str) -> float:
        if same_value(option, value):
            words_ = _flat(option)
            return 99 + words_.startswith(_flat(value)) + (words_ == _flat(value))
        return len(words & set(re.findall(r"\w+", _flat(option))))

    mine = shares(text)
    # two that hold the value whole are both what the request says ("Pune" in "Pune, India" and "Pune Airport")
    rest = [shares(o) for o in others if _flat(o) != _flat(text)]
    return mine > 0 and all(o < mine or o == mine > 98 for o in rest)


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
    shows another option; a date field shows another day, month or year than ``value`` names ("31 February 2027" is not the
    28th). Which number of "03/04/2027" is the month nobody can tell, and "20270318" is not taken apart."""
    if state["list"]:
        labels, wanted = [*map(_flat, state["labels"])], _flat(value)
        fits = [o for o in labels if o == wanted] or [o for o in labels if _stands_in(wanted, o)]
        return bool(fits) and _flat(state["shown"]) not in fits
    there = _MONTH.sub("", state["shown"])
    # a word that is no English month may be one of another language
    if state["type"] != "date" and (
        state["type"] not in ("", "text", "search")
        or _numbers(value)
        or not _names_a_date(_date_parts(state["shown"]), there)
        or re.search(r"[^\W\d_]{3,}", there)
    ):
        return False
    day = _clock(value)[1]
    if state["type"] == "date" and (known := _known_day(day)):
        return state["shown"] != known
    parts = _date_parts(day)
    return _names_a_date(parts, day) and not parts <= _date_parts(state["shown"])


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
