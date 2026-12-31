# Browser Service

AI-assisted element locator extraction for web pages. Give it a page URL and a
plain-English description of an element; it drives a real browser, finds the
element, and returns validated locators.

[![PyPI version](https://badge.fury.io/py/browser-service.svg)](https://pypi.org/project/browser-service/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

## Scope — read this first

This package was extracted from
[Natural-Language-to-Robot-Framework](https://github.com/monkscode/Natural-Language-to-Robot-Framework)
(NLRF) and exists to serve it. It is published to PyPI so that project can pin a
version, not because it is a general-purpose automation library.

Concretely:

- It ships **no runnable entrypoint** — no `__main__`, no console script. You
  mount it into a Flask app yourself.
- Its public API is deliberately small: a version string, a config object, four
  config classes, and four Flask helpers. Everything else is internal and
  changes without notice.
- Configuration falls back to NLRF's settings when that package happens to be
  importable (`src.backend.core.config`). Every such import is wrapped in
  `try/except ImportError`, so the service runs standalone — it just defaults to
  `MODEL_PROVIDER=vertex` instead of reading NLRF's choice.

If you want a browser-automation library, use
[browser-use](https://github.com/browser-use/browser-use) directly — this is a
thin, opinionated service around it.

## Install

```bash
pip install browser-service
```

Requires **Python 3.11 or newer** (`requires-python = ">=3.11,<4.0"`).

## Running it

There is no built-in server. Register the routes onto a Flask app you own and
supply a task processor:

```python
from flask import Flask
from browser_service.api import register_routes

app = Flask(__name__)
register_routes(app, task_processor)   # task_processor: your queue/executor
app.run(host="0.0.0.0", port=4999)
```

NLRF does exactly this in `tools/browser_use_service.py` and talks to the result
over HTTP. It never imports this package's internals.

## HTTP endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Service banner |
| `GET` | `/health` | Health check |
| `GET` | `/probe` | Legacy health check |
| `POST` | `/workflow` | Submit a workflow task — **the primary endpoint** |
| `POST` | `/batch` | Deprecated alias for `/workflow` |
| `GET` | `/query/<task_id>` | Task status by id |
| `GET` | `/tasks` | List tasks with summaries |

## Configuration

Config is nested, not flat. Import the shared instance:

```python
from browser_service.config import config

config.llm.model_provider      # "vertex" (default) | "gemini" | "openrouter"  ("local" is rejected)
config.headless                # bool
config.batch                   # BatchConfig
config.locator                 # LocatorConfig
config.agent_vision_mode
config.max_concurrent_tasks
config.robot_library
```

There is no single resolution rule — it differs per setting. Four read the
environment first and fall back to NLRF's settings when `src.backend.core.config`
is importable:

| Variable | Resolution | Notes |
|---|---|---|
| `MODEL_PROVIDER` | env → NLRF → `vertex` | `gemini`, `vertex` or `openrouter`. **`local` is rejected** — this service requires a Google vision model, and `validate()` reports an error for it |
| `GEMINI_API_KEY` | env → NLRF → unset | required when `MODEL_PROVIDER=gemini` |
| `VERTEXAI_PROJECT` | env → NLRF → unset | required when `MODEL_PROVIDER=vertex` |
| `VERTEXAI_LOCATION` | env → NLRF → unset | required when `MODEL_PROVIDER=vertex` |

One resolves the *other* way round — NLRF wins over the environment:

| Variable | Resolution | Notes |
|---|---|---|
| `GOOGLE_MODEL` | **NLRF → env** → `gemini-2.5-flash` | when NLRF is importable and sets `ONLINE_MODEL`, `GOOGLE_MODEL` is ignored. Any provider prefix is stripped |

The rest read the environment and fall straight through to a built-in default.
They never consult NLRF:

| Variable | Default | Notes |
|---|---|---|
| `VERTEXAI_CREDENTIALS` | unset | service-account JSON path; not an NLRF settings field |
| `OPENROUTER_API_KEY` | unset | required when `MODEL_PROVIDER=openrouter` |
| `OPENROUTER_MODEL` | unset | required when `MODEL_PROVIDER=openrouter`; the full id, e.g. `qwen/qwen3.8-flash` |
| `OPENROUTER_MODEL_SETTINGS` | unset | JSON object, read when `MODEL_PROVIDER=openrouter`: `body` (merged into every request), `omit` (request fields never sent), `point_unit` (`grid` = 0-1000, or `pixel`). Unset = `provider.require_parameters` only, `grid`; a bad value raises at construction |
| `ROBOT_LIBRARY` | `browser` | any other value raises at construction |
| `BROWSER_HEADLESS` | `true` | run without a visible browser |
| `AGENT_VISION_MODE` | `auto` | `auto` or `on`; any other value raises at construction |
| `ENABLE_CUSTOM_ACTIONS` | `true` | ignored: the custom action set is always on; `false` logs a warning |
| `ENABLE_ACTION_FIT` | `true` | E2 action-fit, read-target and extended stability rules |
| `ENABLE_ELEMENT_VERIFIER` | `true` | #62: a model checks each picked element against the step before bs acts (one re-ask, then not found) |
| `MAX_CONCURRENT_TASKS` | `10` | each task spawns a headless Chrome (~250MB) |
| `MAX_AGENT_STEPS` | `15` | agent step ceiling per workflow |
| `MAX_RETRIES_PER_ELEMENT` | `2` | |
| `ELEMENT_TIMEOUT` | `120` | seconds |
| `CONTENT_BASED_RETRIES` | `7` | |
| `COORDINATE_BASED_RETRIES` | `7` | |
| `ELEMENT_TYPE_RETRIES` | `5` | |
| `COORDINATE_OFFSET_ATTEMPTS` | `7` | |
| `CUSTOM_ACTION_TIMEOUT` | `5` | seconds |

These tables are asserted against `config.py` by
`tests/test_docs_match_code.py` — adding a variable without documenting it
fails CI.

## Public API

```python
from browser_service import (
    __version__,
    config,                 # shared BrowserServiceConfig instance
    BrowserServiceConfig,
    BatchConfig,
    LocatorConfig,
    LLMConfig,
)

from browser_service.api import (
    register_routes,
    validate_workflow_request,
    format_task_response,
    format_error_response,
)
```

That is the whole supported surface — it is exactly the two `__all__` lists,
asserted by `tests/test_docs_match_code.py`. Anything else you can import is
internal.

## Element actions

The action dispatcher in `browser_service/agent/registration.py` handles:

| Action | Aliases | Effect |
|---|---|---|
| `input` | `type` | Type text into a field |
| `click` | `submit` | Click an element |
| `select` | — | Choose a dropdown option |
| `check` | `uncheck` | Tick or untick a checkbox, radio or switch: clicked only when its state differs |
| `upload` | — | Give the page's file input a small placeholder under the name in `value`; no file on disk is opened |
| `hover` | — | Rest the pointer on an element |

## Example

Submit a workflow, then poll for the result. This is the only supported way to
drive the service — `process_workflow_task` and the rest of `browser_service.tasks`
are internal, and NLRF itself never imports them.

```bash
curl -X POST http://localhost:4999/workflow   -H 'Content-Type: application/json'   -d '{
    "url": "https://example.com/login",
    "user_query": "Log in with a username",
    "elements": [
      {"id": "elem_1", "description": "Username field", "action": "input"},
      {"id": "elem_2", "description": "Login button",   "action": "click"}
    ]
  }'
# → 202 {"task_id": "...", "status": "processing", "message": "..."}

curl http://localhost:4999/query/<task_id>
```

`elements` is required and must be a non-empty list; `url`, `user_query` and
`session_config` are optional, `enable_custom_actions` is ignored. Submission returns
`429` when `MAX_CONCURRENT_TASKS` tasks are already active.

An element may carry `then`, a list of what the test does right after the
element's own action: `press <Key>`, `click it again`,
`click it again until <element> shows "<text>"`, `go back`, and a step back to an
element whose action is done: `type "<text>" into it`, `type "<text>" into elem_1 again`,
`click elem_1 again` (an id of the request; no `"` in the text). The agent does these,
browser-service does not; any other text is dropped. A `get_text` element may
carry `shows`, the text the test expects there: it is named to the agent to tell
elements apart, and no locator is built from it. One whose elements the test counts
may carry `expects_count`, that number. The agent is not told it. When the page holds
another number, the element verifier judges the group, and the result carries
`page_count` and `page_count_sure`: true only when the verifier confirmed the group
and the page shows all of it, more than one element, with the same number 2 seconds
later, not scrolled. One whose message the test must check, while the request does not say
its words, may carry `wants_text: true`: the result then carries `page_text`, the text of
that one visible element, when it stays the same for a second, was not on the page before
the last action, is no list or field and shows no secret. What the plan typed stands in it
as `{typed}`.

A `select` step matches its `value` with an option's text or value, any letter case. When the one
option that fits reads otherwise, the result carries `option_label`, the label as the page has it
("Set to 75%" for `75%`): `Select Options By  label` needs that one. Never for a secret. In a drawn
dropdown (no `<select>`) the option must stand in the list the click opened, within 5 seconds: once,
or twice with the same whole text (the first is picked); else the step fails. A list that was open
before the click is never picked from.

The address of a group (`group: true`) ends in `>> visible=true` when it finds hidden elements
too and the shown ones are just the `expects_count`, or our own action hid the others (a filter
box). Any other group with hidden elements (a closed menu, a folded list) keeps them.

An element may carry `dialog`, the answer the test gives to the page's own dialogs (alert,
confirm, prompt, beforeunload) while it is this element's turn: `{"action": "accept"}` or
`{"action": "dismiss"}`, with a `text` for a prompt. It ends when the agent asks for another
element: every element it holds for carries it. Without it a dialog is accepted, a prompt
dismissed, and the result of the element whose turn it was carries `dialogs`, the kinds of
them (`["confirm"]`): the caller's test may answer otherwise.

The agent sometimes does by itself what the plan misses. When it did ONE such thing after a
typing step, the page changed by it and the test needs it, that element's result carries
`own_step`: `{"action": "click", "best_locator": ..., "stability": ..., ...}` for the button
beside the field, or `{"action": "press Enter"}`, and its place: `instead_of: "press Enter"`
(the plan's Enter changed nothing on the page) or `before: "elem_3"` (the plan never sent the
form). `idle_enter: true` says that the plan's Enter changed nothing and nothing took its place.

A typing step whose only `then` is `press Enter` may carry `enter_unasked: true`: the user never asked
for that Enter. browser-service then does right after the typing what the test should do, and says it
in `own_step` with `instead_of: "press Enter"`: a click on the field's own button when the page shows
that it worked, or `{"action": "none"}` when the rows on the page answered the typing already or the
plan clicks that button itself next. No such button, or no proof: the agent presses Enter, as without
the mark, and no `own_step` says otherwise.

When the address of a clicked element leads to several elements after that click ("add three
elements"), the result carries another address of the same element that led to it alone before and
after the click, when there is one.

A finished task's `results` carry `page_status`: the HTTP status the page at `url` answered
when it was opened, after every redirect, or `null` when it is not known.
A found element carries `tab`, the browser tab it was found on (1 = the first one looked in),
and `tab_opened_by`, the element whose click opened that tab, only when that is sure.

`secrets` is optional: an object of NAME → value; a step whose value is exactly
`{{NAME}}` is typed with that value, which is never logged or returned.

## Contributing

Issues and pull requests: [GitHub](https://github.com/monkscode/browser-service/issues).

Releases are automated — merging to `main` triggers `.github/workflows/publish.yml`,
which derives the next version from PyPI and publishes. Do not hand-edit the
version in `pyproject.toml`; CI overwrites it at build time.

## License

MIT — see [LICENSE](LICENSE).
