"""``upload``: a small placeholder goes into the page's file input under the planned file's name (plan
2026-12-23, C3; the owner approved that a file reaches the user's site, s1223-7).

Nobody uploaded anything before, so the elements behind an upload were searched on a page that never
showed them. The planned path is a path of the user's machine: only its name is used, nothing on our disk
is opened. What ships is the file input's own address, also when the agent pointed at the button or the
label in front of it: the test's ``Upload File By Selector`` acts on nothing else.

    pytest tests/test_agent/test_upload_step_live.py -m fixture
"""

import asyncio
import logging
from unittest.mock import patch

import pytest

from browser_service.agent.registration import _do_interaction
from browser_service.config import config
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

HIDDEN = 'style="display:none"'
# Every file input reports what it was given; a click that would open a file dialog is counted.
WATCH = """<style>*{margin:0} body{padding:40px} .box{margin:20px 0} button,label,.zone{display:inline-block;
width:160px;height:30px}</style><script>
const got = []; let clicks = 0;
addEventListener('click', () => clicks++, true);
addEventListener('change', async e => {
  if (e.target.type !== 'file') return;
  for (const f of e.target.files) got.push([e.target.dataset.n || e.target.id, f.name, f.type, await f.text()]);
  document.querySelector('.result').textContent = 'Uploaded ' + [...e.target.files].map(f => f.name);
}, true);
</script><h1>Files</h1>"""
RESULT = '<p class="result"></p>'


def _steps(value="report.pdf"):
    # as NLRF sends it: the flag stays beside the action, an upload reads nothing
    upload = {"id": "elem_1", "action": "upload", "locate_only": True, "value": value}
    return [
        {**upload, "description": "the upload field"},
        {"id": "elem_2", "action": "get_text", "description": "the result line"},
    ]


async def _got(page, count=1):
    for _ in range(20):
        if len(await page.evaluate("got")) >= count:
            break
        await asyncio.sleep(0.05)
    return await page.evaluate("got")


# name -> (the page, what the agent points at, whether that has a number, the shipped address)
SHAPES = {
    "plain": ('<div class="box"><input type="file" id="f"></div>', "#f", True, "id=f"),
    "by-its-place": ('<div class="box"><input type="file" id="f"></div>', "#f", False, "id=f"),
    "hidden-behind-a-button": (
        f'<div class="box"><input type="file" name="doc" {HIDDEN}><button class="b">Browse</button></div>',
        ".b",
        True,
        'input[type="file"][name="doc"]',
    ),
    "hidden-behind-its-label": (
        f'<label for="f" class="b">Choose a file</label><p>or</p><input type="file" id="f" {HIDDEN}>',
        ".b",
        True,
        "id=f",
    ),
    "inside-its-label": (
        f'<label class="b">Choose a file<input type="file" {HIDDEN}></label>',
        ".b",
        True,
        'input[type="file"]',
    ),
    "in-a-drop-zone": (
        f'<div class="zone"><p class="b">Drop files here</p><input type="file" id="f" {HIDDEN}></div>',
        ".b",
        False,
        "id=f",
    ),
    "drawn-at-the-end-of-the-page": (
        '<div class="box"><div><div><div><div class="zone b">Drop files here</div></div></div></div></div>'
        '<input type="file" id="dz" style="visibility:hidden;position:absolute;width:0;height:0">',
        ".b",
        False,
        "id=dz",
    ),
    "the-near-one-of-two": (
        f'<div class="box"><input type="file" id="photo" {HIDDEN}><button>Photo</button></div>'
        f'<div class="box"><input type="file" id="f" {HIDDEN}><button class="b">Browse</button></div>',
        ".b",
        True,
        "id=f",
    ),
    "several-allowed": ('<input type="file" id="f" multiple>', "#f", True, "id=f"),
    "other-kinds-wanted": ('<input type="file" id="f" accept=".png,image/*">', "#f", True, "id=f"),
}


@pytest.mark.parametrize("shape", SHAPES)
async def test_the_file_input_gets_a_placeholder_and_its_address_ships(shape):
    html, at, numbered, address = SHAPES[shape]
    async with open_page(WATCH + html + RESULT) as page:
        service = Service(page, _steps(), index={5: at} if numbered else {})
        number = {"element_index": 5} if numbered else {}
        words = (await page.locator(at).first.inner_text()).strip()
        result = await service.call(at, expected_text=words or None, **number)
        assert found(result), result.extracted_content
        assert shipped(result) == address
        assert result.metadata["element_type"] == "file-upload"
        ((_, name, kind, text),) = await _got(page)
        assert (name, kind) == ("report.pdf", "application/pdf")
        assert text and len(text) < 200
        assert await page.evaluate("clicks") == 0  # a click opens a dialog nobody can close
        assert result.long_term_memory == (
            f"elem_1 ✅ upload performed · validated = {address} · DONE · next: elem_2"
        )
        # what the upload shows is there for the next element
        assert await page.locator(".result").inner_text() == "Uploaded report.pdf"


REFUSED = {
    "no-file-input": ('<button class="b">Browse</button>', ".b"),
    "two-beside-it": (
        f'<div><input type="file" id="a"><input type="file" id="b" {HIDDEN}><button class="b">Go</button></div>',
        ".b",
    ),
    "the-label-of-another-field": (
        f'<div><label class="b" for="mail">Mail</label><input id="mail"><input type="file" {HIDDEN}></div>',
        ".b",
    ),
    "far-from-one-that-is-shown": (
        '<div><div><div><div><button class="b">Browse</button></div></div></div></div>'
        '<section><input type="file" id="f"></section>',
        ".b",
    ),
    "far-from-one-with-its-own-label": (
        '<div><div><div><div><button class="b">Browse</button></div></div></div></div>'
        f'<section><label for="f">Photo</label><input type="file" id="f" {HIDDEN}></section>',
        ".b",
    ),
    "bare-page": ('<input type="file" id="f">', (1500, 900)),
}


@pytest.mark.parametrize("shape", REFUSED)
async def test_what_leads_to_no_single_file_input_is_refused(shape, caplog):
    html, at = REFUSED[shape]
    async with open_page(WATCH + html + RESULT) as page:
        numbered = isinstance(at, str)
        service = Service(page, _steps(), index={5: at} if numbered else {})
        number = {"element_index": 5} if numbered else {}
        with caplog.at_level(logging.INFO):
            first = await service.call(at, **number)
            second = await service.call(at, **number)
        assert not found(first) and first.error
        assert "recorded as NOT FOUND" in second.extracted_content and second.error is None
        assert await _got(page) == [] and await page.evaluate("clicks") == 0
        assert "(signal: step-target-no-file-input)" in caplog.text


@pytest.mark.parametrize(
    "path, name",
    [
        ("C:\\Users\\me\\cv.docx", "cv.docx"),
        ("/home/me/cv.docx", "cv.docx"),
        ("..\\files/cv.docx", "cv.docx"),
        ("cv", "cv"),
        ("my cv (2).docx", "my cv (2).docx"),
    ],
)
async def test_only_the_name_of_the_path_is_used(path, name, tmp_path, monkeypatch):
    """An older caller may send a folder. A file of that name on our disk is never opened."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / name).write_text("OUR OWN FILE", encoding="utf-8")
    async with open_page(WATCH + '<input type="file" id="f">' + RESULT) as page:
        service = Service(page, _steps(path), index={5: "#f"})
        assert found(await service.call("#f", element_index=5))
        ((_, sent, _, text),) = await _got(page)
        assert sent == name and "OUR OWN FILE" not in text


@pytest.mark.parametrize("value", [None, "", "C:\\files\\"], ids=["absent", "empty", "folder"])
@pytest.mark.parametrize("flag", [True, False], ids=["flag", "no-flag"])
async def test_an_upload_that_names_no_file_only_locates_the_field(value, flag):
    """The plan's path was a folder or a variable: located as before, no file is chosen."""
    async with open_page(WATCH + '<input type="file" id="f">' + RESULT) as page:
        upload, after = _steps(value)
        upload["locate_only"] = flag
        if value is None:
            del upload["value"]
        service = Service(page, [upload, after], index={5: "#f"})
        for _ in range(2):
            result = await service.call("#f", element_index=5)
            assert shipped(result) == "id=f", result.extracted_content
            assert result.long_term_memory == (
                "elem_1 validated = id=f · locator stored, no action performed · next: elem_2"
            )
        assert await _got(page) == [] and await page.evaluate("clicks") == 0


async def test_a_second_call_uploads_nothing():
    async with open_page(WATCH + '<input type="file" id="f">' + RESULT) as page:
        service = Service(page, _steps(), index={5: "#f"})
        await service.call("#f", element_index=5)
        again = await service.call("#f", element_index=5)
        assert again.long_term_memory == (
            "elem_1 ✅ already performed · validated = id=f · DONE · next: elem_2"
        )
        await asyncio.sleep(0.2)
        assert len(await _got(page)) == 1


async def test_an_input_that_sends_at_once_and_leaves():
    """The page uploads on change and draws itself anew: no error, and the next page is searched."""
    html = """<h1>One</h1><input type="file" id="f" onchange="
      document.body.innerHTML = '<h1>Stored ' + this.files[0].name + '</h1>'">"""
    async with open_page(html) as page:
        service = Service(page, _steps(), index={5: "#f"})
        first = await service.call("#f", element_index=5)
        assert first.long_term_memory.startswith("elem_1 ✅ upload performed")
        service.index = {}
        second = await service.call("h1", element_id="elem_2", expected_text="Stored report.pdf")
        assert found(second) and second.is_done


async def test_without_the_fitness_rules_only_a_file_input_is_given_a_file():
    """ENABLE_ACTION_FIT=false: the pick ships as found; the action still looks at what it is."""
    async with open_page(WATCH + '<button class="b">Browse</button>' + RESULT) as page:
        with patch.object(config.locator, "enable_action_fit", False):
            service = Service(page, _steps(), index={5: ".b"})
            result = await service.call(".b", element_index=5, expected_text="Browse")
        assert found(result) and await _got(page) == []
        assert "elem_1 ⚠️ upload NOT performed: it is no file field · " in result.long_term_memory


# --- the action alone: frame, cover, disabled, replaced ---------------------------------------------


async def _act(page, locator, value="report.pdf", **kw):
    performed = set()
    note, status, _, _ = await _do_interaction(
        None,
        page,
        locator,
        "elem_1",
        None,
        {"elem_1": {"action": "upload", "value": value}},
        performed,
        **kw,
    )
    return note, status, performed


async def test_in_a_frame_the_frames_input_gets_the_file():
    html = '<input type="file" id="f"><iframe id="i" srcdoc="<input type=file id=f>"></iframe>'
    async with open_page(html) as page:
        frame = 'iframe[id="i"]'
        service = Service(page, _steps(), index={5: f"{frame} >>> #f", 6: frame})
        result = await service.call(f"{frame} >>> #f", element_index=5)
        assert shipped(result) == f"{frame} >>> id=f", result.extracted_content
        inner = page.frame_locator(frame).locator("#f")
        assert await inner.evaluate("e => e.files[0].name") == "report.pdf"
        assert await page.locator("#f").evaluate("e => e.files.length") == 0


async def test_a_covered_input_gets_the_file_and_the_cover_no_click():
    html = '<input type="file" id="f"><div style="position:fixed;inset:0;background:#fff">Cookies</div>'
    async with open_page(WATCH + html + RESULT) as page:
        _, status, performed = await _act(page, "id=f")
        assert (status, performed) == ("auto_ok", {"elem_1"})
        assert len(await _got(page)) == 1 and await page.evaluate("clicks") == 0


@pytest.mark.parametrize(
    "html, value, why",
    [
        ('<input type="file" id="f" disabled>', "a.pdf", "it is disabled"),
        ('<fieldset disabled><input type="file" id="f"></fieldset>', "a.pdf", "it is disabled"),
        ('<input type="file" id="f">', "", "the step names no file"),
        ('<input type="file" id="f">', "C:\\files\\", "the step names no file"),
        ('<input type="file" id="f">', "..", "the step names no file"),
        ('<button id="f">Browse</button>', "a.pdf", "it is no file field"),
        ("<p>gone</p>", "a.pdf", "the page did not take the file (TimeoutError)"),
        (
            '<input type="file" id="f" webkitdirectory>',
            "a.pdf",
            "the page did not take the file (Error)",
        ),
    ],
    ids=["disabled", "fieldset", "no-name", "folder", "dots", "button", "gone", "wants-a-folder"],
)
async def test_an_upload_that_cannot_be_made_is_said(html, value, why):
    async with open_page(WATCH + html + RESULT) as page:
        note, status, performed = await _act(page, "id=f", value)
        assert note == f"\n⚠️ upload NOT performed: {why}"
        assert (status, performed) == ("auto_failed", set())
        assert await _got(page, 0) == []


async def test_an_input_drawn_anew_before_the_file_is_set():
    """The locator is resolved when the file is set, not before."""
    html = '<div id="r"><input type="file" id="f" data-n="old"></div>'
    async with open_page(WATCH + html + RESULT) as page:
        await page.evaluate("r.innerHTML = '<input type=file id=f data-n=new>'")
        assert (await _act(page, "id=f"))[1] == "auto_ok"
        ((which, *_),) = await _got(page)
        assert which == "new"
