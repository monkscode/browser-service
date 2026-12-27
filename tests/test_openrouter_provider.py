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
from browser_use.llm.schema import SchemaOptimizer
from pydantic import BaseModel

from browser_service.agent.element_verifier import Verdict
from browser_service.agent.openrouter_client import repair_answer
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
    """A fake OpenRouter: keeps every request body, answers ``content`` (in the tool call if it got a tool)."""

    def __init__(self, content="{}", status=200, as_text=False):
        self.content, self.status, self.as_text, self.bodies = content, status, as_text, []

    def attach(self, llm):
        llm.http_client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        return llm

    def _answer(self, request):
        assert request.headers["authorization"] == f"Bearer {KEY}"
        self.bodies.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "no"}})
        message = {"role": "assistant", "content": self.content}
        if "tools" in self.bodies[-1] and not self.as_text:
            call = {"name": "agent_output", "arguments": self.content}
            message["content"] = None
            message["tool_calls"] = [{"id": "c", "type": "function", "function": call}]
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


def _sent_schema(body):
    if "tools" in body:
        return body["tools"][0]["function"]["parameters"]
    return body["response_format"]["json_schema"]["schema"]


class Reply(BaseModel):
    code: str


def _clients(harness, arm, reasoning=None):
    """(the agent's client, the element checker's clone), as the workflow builds them."""
    from browser_service.tasks import workflow as wf

    model, setting = ARMS[arm]
    if reasoning is not None:
        setting = {**setting, "body": {**setting["body"], "reasoning": reasoning}}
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
        schema = SchemaOptimizer.create_optimized_json_schema(Reply)
        if arm == "H":
            function = {
                "name": "agent_output",
                "description": "Give your whole answer by calling this tool.",
                "parameters": schema,
            }
            answer_shape = {
                "tools": [{"type": "function", "function": function}],
                "tool_choice": "auto",
            }
        else:
            json_schema = {"name": "agent_output", "strict": True, "schema": schema}
            answer_shape = {"response_format": {"type": "json_schema", "json_schema": json_schema}}
        assert body == {
            **answer_shape,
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
        async def run(self, max_steps=None, on_step_start=None, on_step_end=None):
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
        assert "coordinate_x" not in json.dumps(_sent_schema(wire.bodies[0]))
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
            (f"Here it is: {json.dumps(DONE)[:-1]}", "Invalid JSON: expected value"),
            (f"Clicking {{Save}}: {json.dumps(DONE)}", "Invalid JSON: expected value"),
            ('{"action": "click"}', "validation error"),
        ],
        ids=["null", "empty", "broken-after-text", "a-brace-in-the-text", "wrong-shape"],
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


def _ask_real_agent(harness, arm, wire):
    """One call with the agent's real answer model: (its own schema, the actions it reads)."""
    seen = []

    async def steps(agent):
        assert register_custom_actions(agent, elements=ELEMENTS) is True
        await agent._update_action_models_for_page("https://example.test/")
        seen.append(SchemaOptimizer.create_optimized_json_schema(agent.AgentOutput))
        reply = await agent.llm.ainvoke([UserMessage(content="u")], agent.AgentOutput)
        seen.append([a.model_dump(exclude_unset=True) for a in reply.completion.action])

    _run_real_agent(harness, arm, wire, steps)
    return seen


def _repairs(caplog):
    return [m.removeprefix("answer-repaired: ") for m in caplog.messages if "answer-rep" in m]


# Muse Ember 1.1, 22 Dec 2026: every first step looked like this
MUSE = (
    "Opening your account settings page to locate the three controls. "
    '{"evaluation_previous_goal":null,"memory":null,"next_goal":null,"action":'
    '[{"navigate":{"url":"https://portal.example/account","new_tab":false}}]}'
)
OPENED = [{"navigate": {"url": "https://portal.example/account", "new_tab": False}}]
CUT = "text around the JSON cut"
LISTED = "the action object made a list of one"
WRAPPED = "done put into the action list"


class TestAnAnswerWrappedWrong:
    @pytest.mark.parametrize("arm", ["M", "H"])
    @pytest.mark.parametrize(
        "content, actions, repairs",
        [
            (json.dumps(DONE), DONE["action"], []),
            (MUSE, OPENED, [CUT]),
            (f"```json\n{json.dumps(DONE)}\n```", DONE["action"], [CUT]),
            (f"{json.dumps(DONE)}\nDone.", DONE["action"], [CUT]),
            (f"{json.dumps(DONE)}\n{MUSE}", DONE["action"], [CUT]),
            # Qwen3.8 Flash, 22 Dec 2026
            (
                json.dumps({**DONE, "action": {"scroll": {"down": True, "pages": 2.0}}}),
                [{"scroll": {"down": True, "pages": 2.0}}],
                [LISTED],
            ),
            # Claude Haiku 5.5, 22 Dec 2026
            (json.dumps(DONE["action"][0]), DONE["action"], [WRAPPED]),
            (json.dumps({"memory": "m", **DONE["action"][0]}), DONE["action"], [WRAPPED]),
        ],
        ids=[
            "valid",
            "sentence",
            "fence",
            "text-after",
            "two-answers",
            "action-object",
            "bare-done",
            "done-beside-the-memory",
        ],
    )
    def test_the_agent_reads_it(self, workflow_harness, caplog, arm, content, actions, repairs):
        with caplog.at_level(logging.INFO):
            _, read = _ask_real_agent(workflow_harness, arm, _Wire(content, as_text=True))
        assert (read, _repairs(caplog)) == (actions, repairs)

    @pytest.mark.parametrize("arm", ["M", "H"])
    def test_so_does_the_checker(self, workflow_harness, caplog, arm):
        checker = _clients(workflow_harness, arm)[1]
        _Wire('It fits. {"verdict": "match", "reason": "[1]"}', as_text=True).attach(checker)
        with caplog.at_level(logging.INFO):
            reply = asyncio.run(checker.ainvoke([UserMessage(content="u")], Verdict))
        assert reply.completion == Verdict(verdict="match", reason="[1]")
        assert _repairs(caplog) == [CUT]

    @pytest.mark.parametrize("arm", ["M", "H"])
    @pytest.mark.parametrize("content", [{"action": {"code": "x"}}, {"done": {"code": "x"}}])
    def test_another_schema_keeps_its_own_action_and_done(self, workflow_harness, arm, content):
        """browser-use's extract action asks with the caller's own schema, through the same client."""

        class Extracted(BaseModel):
            action: dict | None = None
            done: dict | None = None

        llm = _clients(workflow_harness, arm)[0]
        _Wire(json.dumps(content), as_text=True).attach(llm)
        reply = asyncio.run(llm.ainvoke([UserMessage(content="u")], Extracted))
        assert reply.completion == Extracted(**content)

    @pytest.mark.parametrize(
        "content",
        [
            f" {json.dumps(DONE)}\n",
            '{"memory": "[1]"}',
            '{"done": true}',
            '{"action": [], "done": {"text": "ok"}}',
            "[]",
            "7",
            "none",
            "{",
            "",
        ],
    )
    def test_the_rest_is_kept_byte_for_byte(self, content):
        fields = {"memory": {"anyOf": [{"type": "string"}, {"type": "null"}]}}
        assert repair_answer(content, fields) == content

    def test_a_call_without_a_schema_is_left_alone(self, workflow_harness):
        for arm in "HM":
            llm = _clients(workflow_harness, arm)[0]
            wire = _Wire(MUSE)
            wire.attach(llm)
            reply = asyncio.run(llm.ainvoke([UserMessage(content="u")]))
            assert reply.completion == MUSE
            assert not {"tools", "tool_choice", "response_format"} & set(wire.bodies[0])


class TestClaudeAnswersByATool:
    """Anthropic refuses the agent's strict schema (22 Dec 2026: 17 unions, then "grammar too large")."""

    def test_the_tool_holds_browser_uses_own_schema(self, workflow_harness):
        wire = _Wire(json.dumps(DONE))
        own, read = _ask_real_agent(workflow_harness, "H", wire)
        assert json.dumps(_sent_schema(wire.bodies[0])) == json.dumps(own)
        assert read == DONE["action"]

    @pytest.mark.parametrize(
        "action, repairs",
        [
            (json.dumps(DONE["action"]), ["action was JSON inside a string"]),
            (json.dumps(DONE["action"][0]), ["action was JSON inside a string", LISTED]),
            ('[{"done": {"text": "a\nb", "success": true}}]', ["action was JSON inside a string"]),
        ],
        ids=["list", "object", "raw-newline"],
    )
    def test_a_field_encoded_twice_is_read(self, workflow_harness, caplog, action, repairs):
        """Only a field that cannot be text: a memory of "[1]" stays the text it is."""
        wire = _Wire(json.dumps({**DONE, "memory": "[1]", "action": action}))
        with caplog.at_level(logging.INFO):
            _, read = _ask_real_agent(workflow_harness, "H", wire)
        text = "a\nb" if "a\n" in action else "ok"
        assert read == [{"done": {"text": text, "success": True}}]
        assert _repairs(caplog) == repairs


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
