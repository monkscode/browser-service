"""The second pass after a volatile STEP 0 answer (NLRF weekly d23, jQuery UI autocomplete).

STEP 0 shipped ``id=ui-id-6`` (a session counter, volatile) for the suggestion "India" only because
no stable element-data candidate validated. ``_run_cascade`` then runs the cascade once more with
``skip_element_data_step=True`` under its own timeout, only when the outer step's action is set and is
not a read, the request is not an explicit collection, and STEP 0's answer is found, marked
``step0_volatile``, still labelled volatile and not row-anchored. The second answer ships only when it
is STABLE, ``semantic_match is not False``, not a collection and the same element. Anything else keeps
STEP 0's answer.

The chooser (``_settle_volatile_step0``) is driven directly; the wiring tests drive
find_unique_locator_action with the cascade mocked (same conventions as test_action_fit_actions.py).
"""

import asyncio
from contextlib import contextmanager
from unittest.mock import AsyncMock, patch

import pytest

from browser_service.agent.actions import (
    _same_element,
    _settle_volatile_step0,
    find_unique_locator_action,
)

STEP0 = {
    "found": True,
    "best_locator": "id=ui-id-6",
    "stability": "volatile",
    "step0_volatile": True,
    "element_type": "listitem",
    "element_info": {
        "tagName": "LI",
        "className": "ui-menu-item",
        "parentClassName": "ui-autocomplete",
        "select_id": "ui-id-1",
    },
}
NEW_STABLE = {
    "found": True,
    "best_locator": 'text="India"',
    "stability": "stable",
    "element_type": "",
    "element_info": {"expected_text": "India"},
}
NOT_FOUND = {"found": False, "error": "no element"}


class _Root:
    """A search root for _same_element: locator(sel).element_handle() / .evaluate()."""

    def __init__(self, same=True, raises=False):
        self.same, self.raises, self.selectors = same, raises, []

    def locator(self, selector):
        self.selectors.append(selector)
        return self

    async def element_handle(self, **kwargs):
        if self.raises:
            raise TimeoutError("gone")
        return object()

    async def evaluate(self, js, arg, **kwargs):
        return self.same


async def _settle(second, root=None, step0=None):
    search_again = AsyncMock(side_effect=[second] if isinstance(second, dict) else second)
    out = await _settle_volatile_step0(
        dict(step0 or STEP0), search_again, "click", root or _Root(), None
    )
    return out, search_again


class TestChooser:
    async def test_a_stable_same_element_answer_replaces_step0(self, caplog):
        caplog.set_level("INFO", logger="browser_service.agent.actions")
        out, again = await _settle(dict(NEW_STABLE))
        again.assert_awaited_once()
        assert out["best_locator"] == 'text="India"'
        assert "(signal: volatile-step0-replaced)" in caplog.text
        assert "volatile-step0-kept" not in caplog.text

    async def test_a_replace_merges_step0_element_info_without_select_id(self):
        out, _ = await _settle(dict(NEW_STABLE))
        assert out["element_info"] == {
            "tagName": "LI",
            "className": "ui-menu-item",
            "parentClassName": "ui-autocomplete",
            "expected_text": "India",
        }

    async def test_an_empty_replacement_value_never_erases_a_step0_value(self):
        """CodeRabbit on PR #111: the coordinate step (STEP 3) builds ariaInvalid / parentClassName with
        ``.get(..., "")``; NLRF asserts the invalid state from ariaInvalid, so "" must not erase "true"."""
        step0 = {
            **STEP0,
            "element_info": {
                "tagName": "INPUT",
                "ariaInvalid": "true",
                "parentClassName": "form-group has-error",
                "className": "old",
                "select_id": "ui-id-1",
            },
        }
        coordinate_shaped = {
            **NEW_STABLE,
            "element_info": {
                "tagName": "INPUT",
                "ariaInvalid": "",
                "parentClassName": None,
                "className": "new",  # a non-empty replacement value still wins
                "placeholder": "",  # a key STEP 0 lacks is kept as the replacement gives it
            },
        }
        out, _ = await _settle(coordinate_shaped, step0=step0)
        assert out["element_info"] == {
            "tagName": "INPUT",
            "ariaInvalid": "true",
            "parentClassName": "form-group has-error",
            "className": "new",
            "placeholder": "",
        }

    async def test_a_replace_keeps_step0_element_type_when_the_new_one_is_empty(self):
        out, _ = await _settle(dict(NEW_STABLE))
        assert out["element_type"] == "listitem"

    async def test_a_replace_keeps_the_new_element_type_when_set(self):
        out, _ = await _settle({**NEW_STABLE, "element_type": "link"})
        assert out["element_type"] == "link"

    @pytest.mark.parametrize(
        "second, root, reason",
        [
            pytest.param(dict(NOT_FOUND), _Root(), "found nothing", id="not-found"),
            pytest.param(
                {"found": False, "evidence": "none", "error": "no evidence"},
                _Root(),
                "was refused",
                id="refusal",
            ),
            pytest.param(
                {**NEW_STABLE, "best_locator": 'text="India" >> nth=1', "stability": "positional"},
                _Root(),
                "found only a positional locator",
                id="positional",
            ),
            pytest.param(
                {**NEW_STABLE, "best_locator": "id=ui-id-7", "stability": "volatile"},
                _Root(),
                "found only a volatile locator",  # bare "volatile" is in the signal name itself
                id="volatile",
            ),
            pytest.param(
                # table detection still runs in skip mode; one data row = one node, so it is "same"
                {
                    **NEW_STABLE,
                    "best_locator": "tbody tr",
                    "element_type": "collection",
                    "unique": False,
                },
                _Root(same=True),
                "found a collection",
                id="one-member-collection",
            ),
            pytest.param(
                {**NEW_STABLE, "semantic_match": False},
                _Root(),
                "semantic mismatch",
                id="semantic-mismatch",
            ),
            pytest.param(
                dict(NEW_STABLE), _Root(same=False), "another element", id="other-element"
            ),
            pytest.param(dict(NEW_STABLE), _Root(raises=True), "another element", id="unreadable"),
        ],
    )
    async def test_anything_else_keeps_step0_with_the_reason(self, caplog, second, root, reason):
        caplog.set_level("INFO", logger="browser_service.agent.actions")
        step0 = dict(STEP0)
        out, _ = await _settle(second, root, step0)
        assert out["best_locator"] == "id=ui-id-6"
        assert out["element_info"] == STEP0["element_info"]
        assert "(signal: volatile-step0-kept)" in caplog.text
        assert reason in caplog.text
        assert "volatile-step0-replaced" not in caplog.text
        assert "demotion-kept-candidate" not in caplog.text  # this path names its own signal

    async def test_a_timeout_in_the_second_pass_keeps_step0(self, caplog):
        caplog.set_level("INFO", logger="browser_service.agent.actions")
        out, _ = await _settle(asyncio.TimeoutError())
        assert out["best_locator"] == "id=ui-id-6"
        assert "timed out" in caplog.text
        assert "(signal: volatile-step0-kept)" in caplog.text

    async def test_an_exception_in_the_second_pass_keeps_step0_with_a_warning(self, caplog):
        caplog.set_level("INFO", logger="browser_service.agent.actions")
        out, _ = await _settle(RuntimeError("Execution context was destroyed"))
        assert out["best_locator"] == "id=ui-id-6"
        kept = [r for r in caplog.records if "volatile-step0-kept" in r.getMessage()]
        assert [r.levelname for r in kept] == ["WARNING"]
        assert "RuntimeError" in kept[0].getMessage()
        assert kept[0].exc_info and kept[0].exc_info[0] is RuntimeError  # the traceback is kept

    async def test_a_cancellation_is_not_swallowed(self):
        with pytest.raises(asyncio.CancelledError):
            await _settle(asyncio.CancelledError())

    @pytest.mark.parametrize(
        "step0",
        [
            pytest.param({k: v for k, v in STEP0.items() if k != "step0_volatile"}, id="no-flag"),
            pytest.param({**STEP0, "stability": "stable"}, id="final-label-not-volatile"),
            pytest.param({**STEP0, "found": False}, id="not-found"),
            # its locator names the row; a stable replacement may not, and the row-datum rule
            # would then hand the win to a row-skipping candidate
            pytest.param({**STEP0, "row_anchored": True}, id="row-anchored"),
        ],
    )
    async def test_not_run_without_a_found_still_volatile_step0_answer(self, step0):
        out, again = await _settle(dict(NEW_STABLE), step0=step0)
        again.assert_not_awaited()
        assert out == step0


async def test_same_element_can_silence_its_kept_signal(caplog):
    caplog.set_level("INFO", logger="browser_service.agent.actions")
    same = await _same_element(
        _Root(same=False), dict(NEW_STABLE), dict(STEP0), "click", None, kept_signal=None
    )
    assert same is False
    assert caplog.text == ""


# ---------------------------------------------------------------------------
# Wiring: find_unique_locator_action → _run_cascade
# ---------------------------------------------------------------------------


class _Loc:
    def __init__(self, page):
        self._page = page

    async def count(self):
        return 1

    async def element_handle(self, **kwargs):
        return object()

    async def evaluate(self, js, arg=None, **kwargs):
        return self._page.same


class _Page:
    url = "https://jqueryui.com/autocomplete/"

    def __init__(self, same=True):
        self.same = same

    def locator(self, selector):
        return _Loc(self)

    def frame_locator(self, selector):
        return self

    async def evaluate(self, *args, **kwargs):
        return None


@contextmanager
def _pointed_element_proven():
    """Premise: every pick is the pointed element (point-then-prove reads run on Chromium elsewhere)."""
    with (
        patch("browser_service.agent.actions.pointed_target", new=AsyncMock(return_value=object())),
        patch(
            "browser_service.agent.actions.pointed_target_or_raise",
            new=AsyncMock(return_value=object()),
        ),
        patch("browser_service.agent.actions.proven", new=AsyncMock(return_value=(True, "same"))),
    ):
        yield


async def _call(cascade, action="click", is_collection=False, same=True):
    with (
        patch("browser_service.locators.find_unique_locator_at_coordinates", new=cascade),
        _pointed_element_proven(),
    ):
        return await find_unique_locator_action(
            x=100,
            y=200,
            element_id="elem_1",
            element_description="India in the list of suggestions",
            expected_text="India",
            candidate_locator=None,
            element_data=None,
            page=_Page(same),
            is_collection=is_collection,
            action=action,
        )


class TestWiring:
    async def test_the_second_pass_skips_step0_with_the_same_arguments(self):
        cascade = AsyncMock(side_effect=[dict(STEP0), dict(NEW_STABLE)])
        out = await _call(cascade)
        assert out["best_locator"] == 'text="India"'
        assert "step0_volatile" not in out
        first, second = (c.kwargs for c in cascade.await_args_list)
        assert first["skip_element_data_step"] is False
        assert second["skip_element_data_step"] is True
        assert second["action"] == "click"
        drop = {"skip_element_data_step"}
        assert {k: v for k, v in first.items() if k not in drop} == {
            k: v for k, v in second.items() if k not in drop
        }

    async def test_a_kept_step0_answer_ships_without_the_flag(self):
        positional = {**NEW_STABLE, "stability": "positional"}
        out = await _call(AsyncMock(side_effect=[dict(STEP0), positional]))
        assert out["best_locator"] == "id=ui-id-6"
        assert out["found"] is True
        assert "step0_volatile" not in out

    @pytest.mark.parametrize(
        "action, is_collection",
        [
            pytest.param("get_text", False, id="read-action"),
            pytest.param(None, False, id="action-none"),
            pytest.param("click", True, id="explicit-collection"),
        ],
    )
    async def test_not_run_and_the_flag_is_stripped(self, action, is_collection):
        cascade = AsyncMock(side_effect=[dict(STEP0), dict(NEW_STABLE)])
        out = await _call(cascade, action=action, is_collection=is_collection)
        assert cascade.await_count == 1
        assert out["best_locator"] == "id=ui-id-6"
        assert "step0_volatile" not in out

    async def test_a_row_anchored_step0_answer_ships_unchanged_without_the_flag(self):
        anchored = {
            **STEP0,
            "best_locator": 'tr:has-text("John") >> .css-1x2y3z',
            "row_anchored": True,
        }
        cascade = AsyncMock(side_effect=[dict(anchored), dict(NEW_STABLE)])
        out = await _call(cascade)
        assert cascade.await_count == 1
        assert out["best_locator"] == anchored["best_locator"]
        assert out["row_anchored"] is True
        assert "step0_volatile" not in out

    async def test_a_slow_second_pass_times_out_on_its_own_and_keeps_step0(self, monkeypatch):
        from browser_service.config import config

        monkeypatch.setattr(config.locator, "custom_action_timeout", 0.05, raising=False)
        calls = []

        async def cascade(*args, **kwargs):
            calls.append(kwargs["skip_element_data_step"])
            if kwargs["skip_element_data_step"]:
                await asyncio.sleep(30)
            return dict(STEP0)

        out = await _call(cascade)
        assert calls == [False, True]
        assert out["found"] is True
        assert out["best_locator"] == "id=ui-id-6"
        assert "step0_volatile" not in out

    async def test_the_legacy_cascade_after_a_fit_mode_miss_gets_the_pass_too(self):
        cascade = AsyncMock(side_effect=[dict(NOT_FOUND), dict(STEP0), dict(NEW_STABLE)])
        out = await _call(cascade)
        assert out["best_locator"] == 'text="India"'
        assert out["action_fit"] == "misfit"
        assert "step0_volatile" not in out
        legacy, second = (c.kwargs for c in cascade.await_args_list[1:])
        assert legacy["action"] is None and legacy["skip_element_data_step"] is False
        assert second["action"] is None and second["skip_element_data_step"] is True
