"""The openrouter provider: settings, the HTTP body of both model clients, vision, bad answers, point unit.

Every body is read off a fake HTTP transport behind the client the workflow really builds, so a field that
openai would send as null shows up here. The settings are the six models of the 2026-12 model test.

Referenced by: CI fast lane (no browser, no network).
Depends on: browser_service/config.py, browser_service/tasks/workflow.py, browser_service/agent/registration.py
"""

import asyncio
import json
import logging
import os
import sys
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from browser_use import Agent
from browser_use.browser.session import BrowserSession
from browser_use.browser.views import BrowserStateSummary
from browser_use.dom.views import SerializedDOMState
from browser_use.llm.messages import SystemMessage, UserMessage
from browser_use.llm.openrouter.chat import ChatOpenRouter
from pydantic import BaseModel

from browser_service.agent.registration import _keep_vision_on, register_custom_actions
from browser_service.config import (
    BrowserServiceConfig,
    LLMConfig,
    config,
    parse_openrouter_model_settings,
)
from tests.test_agent.test_coordinate_unit_hint import _run as run_find_locator
from tests.test_agent.test_no_evidence_retry_cap import ELEMENTS, _refusal
from tests.test_agent.test_vision_escalation import FakeAgent as RegistrationAgent
from tests.test_tasks.test_workflow_execution import (  # noqa: F401
    FakeAgent,
    FakeHistory,
    run_workflow,
    workflow_harness,
)

KEY = "or-secret-key"
DEEPSEEK = "deepseek/deepseek-v4.1-flash-1214"
HAIKU = "anthropic/claude-haiku-5.5"


def _setting(reasoning, *hosts, omit=(), unit="grid"):
    provider = {"require_parameters": True, "only": list(hosts)}
    return {
        "body": {"reasoning": reasoning, "provider": provider},
        "omit": list(omit),
        "point_unit": unit,
    }


ARMS = {
    "D": (DEEPSEEK, _setting({"effort": "none"}, "parasail/fp8", "coreweave/fp8")),
    "Q": ("qwen/qwen3.8-flash", _setting({"enabled": False}, "alibaba")),
    "R": ("qwen/qwen4-35b-a3b", _setting({"effort": "none"}, "alibaba", "coreweave/bf16")),
    "L": (
        "google/gemini-3.5-flash-lite",
        _setting({"effort": "minimal"}, "google-ai-studio", omit=["stop"]),
    ),
    "M": ("meta/muse-ember-1.1", _setting({"effort": "minimal"}, "meta", omit=["stop"])),
    "H": (
        HAIKU,
        _setting({"effort": "none"}, "anthropic", omit=["temperature"], unit="pixel"),
    ),
}


def _config(settings="", **env):
    """A real config built from the environment, NLRF's settings blocked."""
    base = {
        "MODEL_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": KEY,
        "OPENROUTER_MODEL": DEEPSEEK,
        "OPENROUTER_MODEL_SETTINGS": settings
        if isinstance(settings, str)
        else json.dumps(settings),
        "ROBOT_LIBRARY": "browser",
    }
    with (
        patch.dict(os.environ, {**base, **env}),
        patch.dict(sys.modules, {"src.backend.core.config": None}),
    ):
        return BrowserServiceConfig()


class _Wire:
    """A fake OpenRouter: keeps every request body, answers ``content``."""

    def __init__(self, content="{}", status=200):
        self.content, self.status, self.bodies = content, status, []

    def attach(self, llm):
        llm.http_client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        return llm

    def _answer(self, request):
        assert request.headers["authorization"] == f"Bearer {KEY}"
        self.bodies.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "no"}})
        message = {"role": "assistant", "content": self.content}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [choice],
                "usage": usage,
            },
        )


def _on_the_built_http_client(llm, answer):
    """Fake the wire under the http client the workflow built, its hooks kept."""
    llm.http_client._transport, llm.http_client._mounts = httpx.MockTransport(answer), {}


class Reply(BaseModel):
    code: str


def _clients(harness, arm):
    """(the agent's client, the element checker's clone), as the workflow builds them."""
    from browser_service.tasks import workflow as wf

    model, setting = ARMS[arm]
    harness.config.llm = _config(setting, OPENROUTER_MODEL=model).llm
    harness.config.locator.enable_element_verifier = True

    class Tracker:
        def register_llm(self, llm):
            pass

    with (
        patch.object(wf, "register_custom_actions", return_value=True) as register,
        patch.object(FakeAgent, "token_cost_service", Tracker(), create=True),
    ):
        run_workflow(harness)
    return harness.agent.init_kwargs["llm"], register.call_args.kwargs["verifier_llm"]


class TestConfig:
    def test_unset_settings_are_the_defaults(self):
        llm = _config().llm
        assert llm.openrouter_model == DEEPSEEK
        assert llm.openrouter_body == {"provider": {"require_parameters": True}}
        assert (llm.openrouter_omit, llm.point_unit) == ([], "grid")
        assert _config().validate() == []

    def test_the_settings_are_kept_as_given(self):
        model, setting = ARMS["H"]
        llm = _config(setting, OPENROUTER_MODEL=model).llm
        assert {
            "body": llm.openrouter_body,
            "omit": llm.openrouter_omit,
            "point_unit": llm.point_unit,
        } == setting

    @pytest.mark.parametrize("name", ["OPENROUTER_API_KEY", "OPENROUTER_MODEL"])
    def test_validate_names_what_is_missing(self, name):
        assert _config(**{name: ""}).validate() == [f"{name} environment variable is not set"]

    def test_the_key_is_in_no_repr_and_no_log(self, caplog):
        with caplog.at_level(logging.DEBUG):
            cfg = _config()
        assert cfg.llm.openrouter_api_key == KEY
        assert KEY not in repr(cfg.llm) and KEY not in caplog.text

    @pytest.mark.parametrize(
        "raw, why",
        [
            ("{", "not valid JSON"),
            ("[]", "must be a JSON object"),
            ('{"boddy": {}}', "unknown key"),
            ('{"body": []}', "must be JSON objects"),
            ('{"body": {"provider": "x"}}', "must be JSON objects"),
            ('{"body": {"provider": {"require_parameters": false}}}', "require_parameters"),
            ('{"omit": "stop"}', "omit must be a list"),
            ('{"omit": [1]}', "omit must be a list"),
            ('{"omit": ["model"]}', "omit cannot name"),
            ('{"omit": ["messages"]}', "omit cannot name"),
            ('{"omit": ["stream"]}', "omit cannot name"),
            ('{"omit": ["usage"]}', "omit cannot name"),
            ('{"omit": ["provider"]}', "omit cannot name"),
            ('{"body": {"reasoning": {}}, "omit": ["reasoning"]}', "omit cannot name"),
            ('{"point_unit": "px"}', "point_unit must be"),
            ('{"point_unit": null}', "point_unit must be"),
        ],
    )
    def test_a_bad_value_stops_the_start(self, raw, why):
        with pytest.raises(ValueError, match=f"OPENROUTER_MODEL_SETTINGS: .*{why}"):
            _config(raw)

    def test_the_other_providers_do_not_read_it(self):
        cfg = _config("{", MODEL_PROVIDER="gemini", GEMINI_API_KEY="g")
        assert cfg.validate() == []
        assert cfg.llm.openrouter_api_key == "" and cfg.llm.point_unit is None


class TestTheWire:
    @pytest.mark.parametrize("arm", ARMS)
    @pytest.mark.parametrize("client", [0, 1], ids=["agent", "checker"])
    def test_the_whole_body(self, workflow_harness, arm, client):
        """Nothing else goes out: with require_parameters an extra parameter can leave no host."""
        llm = _clients(workflow_harness, arm)[client]
        wire = _Wire('{"code": "x"}')
        wire.attach(llm)
        messages = [SystemMessage(content="s"), UserMessage(content="u")]
        answer = asyncio.run(llm.ainvoke(messages, Reply))

        assert answer.completion == Reply(code="x")
        model, setting = ARMS[arm]
        (body,) = wire.bodies
        assert body.pop("response_format")["json_schema"]["strict"] is True
        assert body == {
            "model": model,
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
            ],
            **({} if arm == "H" else {"temperature": 0.1}),
            **setting["body"],
        }

    def test_the_checker_is_its_own_clone_with_the_same_settings(self, workflow_harness):
        agent_llm, checker = _clients(workflow_harness, "D")
        assert checker is not agent_llm
        assert checker.extra_body == agent_llm.extra_body
        assert (agent_llm.max_retries, checker.max_retries) == (1, 1)

    @pytest.mark.parametrize("client", [0, 1], ids=["agent", "checker"])
    def test_one_retry(self, workflow_harness, client):
        llm = _clients(workflow_harness, "D")[client]
        wire = _Wire(status=500)
        wire.attach(llm)
        with pytest.raises(Exception, match="500"):
            asyncio.run(llm.ainvoke([UserMessage(content="u")], Reply))
        assert len(wire.bodies) == 2

    @pytest.mark.parametrize("client", [0, 1], ids=["agent", "checker"])
    @pytest.mark.parametrize(
        "body, status",
        [
            ({"error": {"code": 429, "message": "slow down"}}, 429),
            ({"error": {"code": 402, "message": "no credit"}, "choices": []}, 402),
            ({"error": {"code": "server_error", "message": "down"}, "choices": None}, 502),
            ({"error": "down"}, 502),
            ({"choices": [{"message": None, "error": {"code": 429, "message": "slow down"}}]}, 429),
        ],
        ids=["no-choices", "empty-choices", "code-is-a-word", "error-is-text", "in-the-choice"],
    )
    def test_an_error_inside_a_200_is_that_error(
        self, workflow_harness, caplog, client, body, status
    ):
        llm = _clients(workflow_harness, "D")[client]
        _on_the_built_http_client(llm, lambda _: httpx.Response(200, json=body))
        with (
            caplog.at_level(logging.DEBUG),
            pytest.raises(Exception, match=rf"^Error code: {status} - \{{'error': ") as raised,
        ):
            asyncio.run(llm.ainvoke([UserMessage(content="u")], Reply))
        assert raised.value.status_code == status
        assert KEY not in caplog.text

    @pytest.mark.parametrize("content", ['{"code": "x"}', '{"other": 1}', None])
    def test_an_answer_is_not_touched(self, workflow_harness, content):
        """Good, wrong shape, empty: the same result with and without the hook."""

        def outcome(hooked):
            llm = _clients(workflow_harness, "D")[0]
            wire = _Wire(content)
            if hooked:
                _on_the_built_http_client(llm, wire._answer)
            else:
                wire.attach(llm)
            try:
                return asyncio.run(llm.ainvoke([UserMessage(content="u")], Reply)).completion
            except Exception as exc:
                return str(exc), exc.status_code

        assert outcome(True) == outcome(False)

    def test_a_streamed_or_non_json_body_is_left_alone(self):
        from browser_service.tasks.workflow import _raise_status_of_error_body

        async def go():
            async def events():
                yield b'data: {"error": {"code": 429}}'

            stream = httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=events()
            )
            await _raise_status_of_error_body(stream)
            assert (stream.status_code, stream.is_stream_consumed) == (200, False)
            for text in ("<html>", "[]", "null", '{"choices": ["x"]}', '{"choices": {"a": 1}}'):
                page = httpx.Response(200, text=text)
                await _raise_status_of_error_body(page)
                assert (page.status_code, page.text) == (200, text)

        asyncio.run(go())

    def test_the_key_is_not_logged(self, workflow_harness, caplog):
        with caplog.at_level(logging.DEBUG):
            llm = _clients(workflow_harness, "D")[0]
            _Wire('{"code": "x"}').attach(llm)
            asyncio.run(llm.ainvoke([UserMessage(content="u")], Reply))
        assert f"model={DEEPSEEK}" in caplog.text
        assert KEY not in caplog.text


@pytest.mark.parametrize("provider", ["gemini", "vertex"])
def test_the_google_clients_are_built_as_before(workflow_harness, provider):
    """The exact arguments, and the agent's vision setting is left to browser-use."""
    from browser_service.tasks import workflow as wf

    llm = workflow_harness.config.llm = LLMConfig(
        model_provider=provider,
        google_api_key="g",
        google_model="gemini-3.8-flash",
        vertexai_project="p",
        vertexai_location="global",
        vertexai_credentials="c",
    )
    make = wf.Agent.side_effect

    def make_blind(**kwargs):
        agent = make(**kwargs)
        agent.settings.use_vision = "browser-use's own"
        return agent

    wf.Agent.side_effect = make_blind
    run_workflow(workflow_harness)

    auth = {
        "gemini": {"api_key": "g"},
        "vertex": {
            "vertexai": True,
            "credentials": "c",
            "project": "p",
            "location": "global",
        },
    }[provider]
    workflow_harness.chat_google.assert_called_once_with(
        model=llm.google_model, temperature=0.1, thinking_budget=0, **auth
    )
    assert workflow_harness.agent.settings.use_vision == "browser-use's own"


DONE = {
    "evaluation_previous_goal": "",
    "memory": "",
    "next_goal": "",
    "action": [{"done": {"text": "ok", "success": True}}],
}


def _run_real_agent(harness, arm, wire, steps, vision_mode="auto"):
    """Run the workflow with browser-use's real Agent; ``steps`` drives it instead of a browser."""
    from browser_service.tasks import workflow as wf

    model, setting = ARMS[arm]
    harness.config.llm = _config(setting, OPENROUTER_MODEL=model).llm
    harness.config.agent_vision_mode = vision_mode
    built = []

    class SteppedAgent(Agent):
        async def run(self, max_steps=None, on_step_end=None):
            state = BrowserStateSummary(
                dom_state=SerializedDOMState(_root=None, selector_map={}),
                url="https://example.test/",
                title="t",
                tabs=[],
                screenshot="iVBORw0KGgo=",
            )
            with patch.object(
                BrowserSession, "get_browser_state_summary", AsyncMock(return_value=state)
            ):
                await steps(self)
            return FakeHistory([])

    def make(**kwargs):
        wire.attach(kwargs["llm"])
        kwargs["browser_session"] = BrowserSession(headless=True)
        kwargs["calculate_cost"] = False  # it would download price lists
        built.append(SteppedAgent(**kwargs))
        return built[-1]

    wf.Agent.side_effect = make
    run_workflow(harness)
    assert built, harness.updates
    return built[0]


def _images(body):
    parts = [p for m in body["messages"] if isinstance(m["content"], list) for p in m["content"]]
    return [p for p in parts if p["type"] == "image_url"]


class TestTheRealAgent:
    @pytest.mark.parametrize("arm", ARMS)
    def test_a_failed_locator_step_brings_the_screenshot(self, workflow_harness, arm):
        """'auto': blind first, sighted after a failed step — also for a name holding "deepseek"."""
        flipped = []

        async def steps(agent):
            await agent.step()
            flipped.append(_keep_vision_on(agent))
            await agent.step()

        wire = _Wire(json.dumps(DONE))
        agent = _run_real_agent(workflow_harness, arm, wire, steps)

        assert flipped == [True]
        assert [len(_images(b)) for b in wire.bodies] == [0, 1]
        # what browser-use decides by model name: no coordinate clicking for any of the six
        assert "coordinate_x" not in json.dumps(wire.bodies[0]["response_format"])
        assert agent.settings.llm_timeout == (90 if arm in "DH" else 75)

    def test_vision_mode_on_is_kept_for_deepseek(self, workflow_harness):
        async def steps(agent):
            await agent.step()

        wire = _Wire(json.dumps(DONE))
        _run_real_agent(workflow_harness, "D", wire, steps, vision_mode="on")
        assert len(_images(wire.bodies[0])) == 1

    @pytest.mark.parametrize(
        "content, shown",
        [
            (None, "Failed to parse structured output"),
            ("", "Invalid JSON: EOF while parsing"),
            (f"Here it is: {json.dumps(DONE)}", "Invalid JSON: expected value"),
            (f"{json.dumps(DONE)}\nDone.", "Invalid JSON: trailing characters"),
            ('{"action": "click"}', "validation error"),
        ],
        ids=["null", "empty", "text-before", "text-after", "wrong-shape"],
    )
    def test_a_bad_answer_is_one_failed_step(self, workflow_harness, caplog, content, shown):
        """Not a crash: the step fails with the reason in the log, and the next step runs."""
        wire = _Wire(content)
        errors = []

        async def steps(agent):
            await agent.step()
            errors.append(agent.state.last_result[0].error)
            assert agent.state.consecutive_failures == 1
            wire.content = json.dumps(DONE)
            await agent.step()
            errors.append(agent.state.last_model_output.action[0].model_dump(exclude_none=True))

        logging.getLogger("browser_use").addHandler(caplog.handler)
        try:
            _run_real_agent(workflow_harness, "D", wire, steps)
        finally:
            logging.getLogger("browser_use").removeHandler(caplog.handler)

        assert shown in errors[0]
        assert errors[1]["done"]["text"] == "ok"
        assert any("Result failed 1/" in m and shown in m for m in caplog.messages)


def _point_fields(unit):
    agent = RegistrationAgent()
    with patch.object(config.llm, "point_unit", unit):
        assert register_custom_actions(agent, elements=ELEMENTS) is True
    model = agent.tools.registry.registry.actions["find_unique_locator"].param_model
    return [model.model_fields[axis].description for axis in "xy"]


class TestPointUnit:
    def test_nothing_is_stated_for_gemini_and_vertex(self):
        assert _point_fields(None) == [
            "X coordinate of element center",
            "Y coordinate of element center",
        ]

    def test_grid_is_stated(self):
        assert _point_fields("grid") == [
            "X coordinate of element center, 0-1000 of the screenshot width "
            "((0, 0) is the top-left corner)",
            "Y coordinate of element center, 0-1000 of the screenshot height "
            "((0, 0) is the top-left corner)",
        ]

    def test_pixel_is_stated(self):
        assert _point_fields("pixel") == [
            "X coordinate of element center, in pixels of the 1920x1080 screenshot, 0-1920 "
            "((0, 0) is the top-left corner)",
            "Y coordinate of element center, in pixels of the 1920x1080 screenshot, 0-1080 "
            "((0, 0) is the top-left corner)",
        ]

    @pytest.mark.parametrize(
        "unit, scaled, second_reading",
        [
            (None, (960, 324), (500, 300)),
            ("grid", (960, 324), (500, 300)),
            ("pixel", (500, 300), None),
        ],
    )
    def test_the_point_the_engine_gets(self, unit, scaled, second_reading):
        async def go():
            engine = AsyncMock(return_value=_refusal("elem_1"))
            with patch("tests.test_agent.test_coordinate_unit_hint.AsyncMock") as make:
                make.return_value = engine
                (reply,) = await run_find_locator(
                    [("elem_1", None)], {"x": 500, "y": 300, "element_description": "d"}
                )
            return engine.call_args.kwargs, reply.error

        with patch.object(config.llm, "point_unit", unit):
            seen, reply = asyncio.run(go())
        assert (seen["x"], seen["y"]) == scaled
        assert seen["pixel_point"] == second_reading
        # the "0-1000 grid, not page pixels" reply would contradict what a pixel model was told
        assert ("0-1000 grid" in reply) is (unit != "pixel")

    @pytest.mark.parametrize("viewport", [(1920, 1080), (1905, 1080)])
    def test_every_pixel_comes_back_as_itself(self, viewport):
        from types import SimpleNamespace

        from browser_service.agent.registration import _pixels_to_grid

        class Point(BaseModel):
            x: float
            y: float

        session = SimpleNamespace(_original_viewport_size=viewport)
        for pixel in range(viewport[1]):
            grid = _pixels_to_grid(Point(x=pixel, y=pixel), session)
            assert int(grid.x / 1000 * viewport[0]) == pixel
            assert int(grid.y / 1000 * viewport[1]) == pixel
