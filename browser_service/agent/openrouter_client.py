"""The OpenRouter model client: ChatOpenRouter that also reads a right answer wrapped wrong.

Not every host enforces the answer schema: a model may put a sentence before its JSON, give one action as an
object instead of a list, or answer ``{"done": ...}`` without the action list. Such an answer is put right before
ChatOpenRouter parses it; no value is guessed.

Claude gets the schema as one tool without ``strict``, as browser-use's own Anthropic client sends it: Anthropic
compiles a strict schema and refuses the agent's (HTTP 400, "The compiled grammar is too large").

Referenced by: browser_service/tasks/workflow.py (the agent's client and the element checker's clone).
Depends on: browser-use's ChatOpenRouter.
"""

import json
import logging
from typing import Any

from browser_use.llm.openrouter.chat import ChatOpenRouter
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


def repair_answer(content: str, fields: dict[str, Any], acts: bool = True) -> str:
    """``content`` with its wrapping repaired, or unchanged.

    ``fields``: the schema of each top-level field that may come encoded twice, as JSON inside a string.
    ``acts``: the schema asks for a list of actions; another one may have an "action" or "done" of its own.
    """
    try:
        answer = json.loads(content)
    except ValueError:
        try:
            # shortcut: a "{" inside the leading sentence stays a failed step, try the next one if a model does it
            start = content.index("{")
            answer, end = json.JSONDecoder().raw_decode(content, start)
        except ValueError:
            return content
        content = content[start:end]
        logger.info("answer-repaired: text around the JSON cut")
    if not isinstance(answer, dict):
        return content

    repaired = False
    for name, field in fields.items():
        value = answer.get(name)
        kinds = [kind.get("type") for kind in field.get("anyOf", [field])]
        if not isinstance(value, str) or "string" in kinds:
            continue
        try:
            value = json.loads(value, strict=False)  # not strict: raw newlines in its texts
        except ValueError:
            continue
        if isinstance(value, (list, dict)):
            answer[name], repaired = value, True
            logger.info("answer-repaired: %s was JSON inside a string", name)
    if acts and "action" not in answer and isinstance(answer.get("done"), dict):
        answer["action"], repaired = [{"done": answer.pop("done")}], True
        logger.info("answer-repaired: done put into the action list")
    if acts and isinstance(answer.get("action"), dict):
        answer["action"], repaired = [answer["action"]], True
        logger.info("answer-repaired: the action object made a list of one")
    return json.dumps(answer) if repaired else content


class RepairingChatOpenRouter(ChatOpenRouter):
    """ChatOpenRouter whose answers go through repair_answer, and whose Claude answers by a tool."""

    def get_client(self) -> AsyncOpenAI:
        if not hasattr(self, "_client"):
            completions = super().get_client().chat.completions
            create = completions.create

            async def create_and_repair(**kwargs):
                if "response_format" not in kwargs:
                    return await create(**kwargs)
                answer_format = kwargs["response_format"]["json_schema"]
                if self.model.startswith("anthropic/"):
                    del kwargs["response_format"]
                    function = {
                        "name": answer_format["name"],
                        "description": "Give your whole answer by calling this tool.",
                        "parameters": answer_format["schema"],
                    }
                    kwargs["tools"] = [{"type": "function", "function": function}]
                    # no Anthropic host on OpenRouter takes a forced tool (404, "tool_choice")
                    kwargs["tool_choice"] = "auto"
                response = await create(**kwargs)
                message = response.choices[0].message
                fields = {}
                if "tools" in kwargs and message.tool_calls:
                    message.content = message.tool_calls[0].function.arguments
                    # not strict: nothing kept a list from coming as text
                    fields = answer_format["schema"]["properties"]
                if message.content:
                    actions = answer_format["schema"].get("properties", {}).get("action", {})
                    message.content = repair_answer(
                        message.content, fields, acts=actions.get("type") == "array"
                    )
                return response

            setattr(completions, "create", create_and_repair)
        return self._client
