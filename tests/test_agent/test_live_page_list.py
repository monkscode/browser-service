"""The page list of real browser-use on local pages, with and without ``page_list`` (NLRF 2.0, 1a).

pytest tests/test_agent/test_live_page_list.py -m live
"""

import asyncio
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from playwright.async_api import async_playwright

from browser_service.agent import page_list
from tests.test_agent.test_page_list import plain_list  # noqa: F401  (autouse fixture)

pytestmark = [pytest.mark.integration, pytest.mark.live]

KEYS = "".join(f"<span style='cursor:pointer' onclick='1'>{k}</span> " for k in "789x+=")
STYLE = "<style>td,th{padding:0 4px;font:11px/13px Arial}</style>"


@asynccontextmanager
async def browser():
    from browser_use.browser.session import BrowserSession
    from browser_use.dom.service import DomService

    session = BrowserSession(
        headless=True,
        viewport={"width": 1920, "height": 1080},
        no_viewport=False,
        cross_origin_iframes=True,
    )
    await session.start()
    driver = await async_playwright().start()
    try:
        connected = await driver.chromium.connect_over_cdp(session.cdp_url)
        page = connected.contexts[0].pages[0]

        async def state(html=None, before=None):
            if html is not None:
                await page.set_content(f"<body>{html}</body>")
            await asyncio.sleep(0.6)
            dom = DomService(browser_session=session)
            return (await dom.get_serialized_dom_tree(previous_cached_state=before))[0]

        yield page, state
    finally:
        await driver.stop()
        await session.kill()


def shown(state):
    return state.llm_representation()


def shadow_counts(state):
    """The shadow hosts of the <page_stats> line, which browser-use counts by the same mark."""
    from browser_use.agent.prompts import AgentMessagePrompt

    stats = AgentMessagePrompt._extract_page_statistics(
        SimpleNamespace(browser_state=SimpleNamespace(dom_state=state))
    )
    return stats["shadow_open"], stats["shadow_closed"]


ROOTS = """<input placeholder=Name><textarea></textarea><select><option>a</option></select>
<div id=o onclick=1 style='height:30px'></div><div id=c onclick=1 style='height:30px'></div>
<script>o.attachShadow({mode:'open'}).innerHTML='<button>9</button><input placeholder=In>';
c.attachShadow({mode:'closed'}).innerHTML='<button>8</button>'</script>"""


async def test_numbers_frames_and_shadow_roots_stay():
    pages = {
        "keys": f"<h1>Calc</h1><div>{KEYS}</div>",
        "frame": f'<iframe width=600 height=200 srcdoc="<div>{KEYS}</div><p>Text</p>"></iframe>',
        "roots": ROOTS,
        "links": "<nav><a href=#a>A</a> | <a href=#b>2</a> * <a href=#c>\u203a</a></nav>",
    }
    async with browser() as (_page, state):
        for name, html in pages.items():
            before = await state(html)
            plain = before.llm_representation()
            assert page_list.show_the_whole_page()
            after = await state()
            full = shown(after)
            assert sorted(before.selector_map) == sorted(after.selector_map), name
            # Only lines of one character are new, nothing else moved.
            kept = [line for line in full.split("\n") if len(line.strip()) != 1]
            assert kept == re.sub(
                r"\|SHADOW\(open\)\|(?=\S*<(input|textarea|select))", "", plain
            ).split("\n")
            if name == "roots":
                assert shadow_counts(after) == (1, 1) and shadow_counts(before)[0] > 1
                assert "|SHADOW(open)|[" in full and "|SHADOW(closed)|[" in full
                assert re.search(r"<button />\n\s*9\n", full) and re.search(
                    r"<button />\n\s*8\n", full
                )
            else:
                assert len(full.split("\n")) > len(plain.split("\n"))
            _plain_again()


def _plain_again():
    """browser-use's own list back, for the next page of the same browser."""
    from browser_use.dom.serializer.serializer import DOMTreeSerializer

    own = DOMTreeSerializer._create_simplified_tree.__wrapped__
    DOMTreeSerializer._create_simplified_tree = own
    DOMTreeSerializer.serialize_tree = staticmethod(DOMTreeSerializer.serialize_tree.__wrapped__)
    setattr(DOMTreeSerializer, page_list._INSTALLED, False)


HIDDEN = {
    "display none": "<p style='display:none'>{t}</p>",
    "visibility": "<p style='visibility:hidden'>{t}</p>",
    "opacity": "<p style='opacity:0'>{t}</p>",
    "far below": "<p style='position:absolute;top:9000px'>{t}</p>",
    "drawing": "<svg width=50 height=50><text y=20>{t}</text></svg>",
    "covered": "<p style='position:absolute;top:500px'>{t}</p>"
    "<div style='position:absolute;top:490px;width:200px;height:90px;background:red'></div>",
    "covered button": "<button style='position:absolute;top:500px;width:30px'>{t}</button>"
    "<div style='position:absolute;top:490px;width:200px;height:90px;background:red'></div>",
    "part of a button": "<button style='width:90px'><span style='background:red'><i>{t}</i></span></button>",
    "no box of its own": "<div style='height:0;width:0'><b>{t}</b></div>",
    "read by no one": "<span aria-hidden=true>{t}</span>",
    "summary": "<details open><summary>{t}</summary>in it</details>",
    "option": "<select style='width:90px'><option>{t}</option></select>",
}


async def test_one_character_is_shown_and_hidden_like_two():
    page_list.show_the_whole_page()
    async with browser() as (_page, state):
        for name, html in HIDDEN.items():
            lists = []
            for sign in ("\u00a7", "\u00a7\u00a7"):
                text = shown(await state(html.format(t=sign) + "<p>The end</p>"))
                lists.append(re.sub(r"\[\d+\]", "[n]", text))
            one, two = lists
            assert one.replace("\u00a7", "\u00a7\u00a7") == two, name


async def test_a_new_button_of_one_character_gets_its_mark():
    page_list.show_the_whole_page()
    async with browser() as (page, state):
        first = await state(f"<div>{KEYS}</div>")
        await page.evaluate(
            "document.querySelector('div').insertAdjacentHTML('beforeend', '<button>5</button>')"
        )
        second = shown(await state(before=first))
        assert re.findall(r"\*\[\d+\].*\n.*", second) == [
            re.search(r"\*\[\d+\]<button />\n\t5", second)[0]
        ]


async def test_a_password_is_never_written():
    page_list.show_the_whole_page()
    async with browser() as (page, state):
        await state(
            "<input id=p type=password><input id=q type=password value=\u00b6><b>\u00a7</b>"
        )
        for typed in ("\u00b6", "\u00b6\u00b6", "\u00b6\u00b6\u00b6word"):
            await page.fill("#p", typed)
            text = shown(await state())
            assert "\u00a7" in text and "\u00b6" not in text and "\u2022" not in text


async def test_a_large_table_keeps_the_button_under_it():
    """140 x 20 digits: over the 40,000 characters where browser-use cuts by itself. The digits are bounded."""
    page_list.show_the_whole_page()
    head = "".join(f"<th>C{c}</th>" for c in range(20))
    async with browser() as (_page, state):
        for rows in (100, 140):
            body = "".join(
                f"<tr><td>Row name {r}</td>{''.join(f'<td>{r * c % 10}</td>' for c in range(20))}</tr>"
                for r in range(rows)
            )
            table = (
                f"{STYLE}<table><tr><th>N</th>{head}</tr>{body}</table><button>Save order</button>"
            )
            text = shown(await state(table))
            assert "Save order" in text and len(text) < page_list.MAX_LIST_CHARS
            assert len(re.findall(r"^\s*\S$", text, re.M)) == page_list.MAX_ELSEWHERE
        assert text.index("Save order") > 40_000
