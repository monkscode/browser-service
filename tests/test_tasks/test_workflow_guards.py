"""The guard conditions of process_workflow_task(). No browser, no model, no internet: starting the browser fails at once."""

import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _minimal_session_config() -> dict:
    """Return a minimal session config for tests."""
    return {
        "headless": True,
        "viewport": {"width": 1280, "height": 720},
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def make_processor():
    """Factory fixture: creates TaskProcessor + ThreadPoolExecutor pairs per test.

    Each call to the returned factory allocates a fresh executor and registers
    it for teardown. All executors are shut down with wait=True after the test
    so no worker threads outlive the test that created them.
    """
    from browser_service.tasks.processor import TaskProcessor

    executors = []

    def _make(task_id: str) -> TaskProcessor:
        exc = ThreadPoolExecutor(max_workers=1)
        executors.append(exc)
        tp = TaskProcessor(exc)
        tp.submit_task(task_id, lambda: None)
        return tp

    yield _make

    for exc in executors:
        exc.shutdown(wait=True)


class TestProcessWorkflowTaskGuards:
    @staticmethod
    def _mock_browser():
        """Patch BrowserSession so tests don't launch a real browser."""
        mock_session = MagicMock()
        mock_session.start = AsyncMock(side_effect=RuntimeError("mock: no browser in test"))
        return patch("browser_use.browser.session.BrowserSession", return_value=mock_session)

    def test_raises_on_none_tasks_dict(self):
        """task_processor=None raises ValueError immediately, no browser launched."""
        from browser_service.tasks.workflow import process_workflow_task

        with pytest.raises(ValueError, match="task_processor"):
            process_workflow_task(
                task_id="guard-test",
                elements=[{"id": "e1", "description": "button", "action": "click"}],
                url="https://example.com",
                user_query="click",
                session_config=_minimal_session_config(),
                task_processor=None,
            )

    def test_started_at_is_positive_timestamp(self, make_processor):
        """started_at value is a positive Unix timestamp."""
        from browser_service.tasks.workflow import process_workflow_task

        tp = make_processor("ts-test")
        with self._mock_browser():
            process_workflow_task(
                task_id="ts-test",
                elements=[{"id": "e1", "description": "link", "action": "click"}],
                url="https://example.com",
                user_query="click the link",
                session_config=_minimal_session_config(),
                task_processor=tp,
            )
        started = tp.get_task_status("ts-test").get("started_at", 0)
        assert started > 0
        # Should be roughly "now" — within the last minute
        assert abs(started - time.time()) < 60

    def test_message_is_non_empty_string(self, make_processor):
        """Task entry contains a non-empty message string."""
        from browser_service.tasks.workflow import process_workflow_task

        tp = make_processor("msg-test")
        with self._mock_browser():
            process_workflow_task(
                task_id="msg-test",
                elements=[{"id": "e1", "description": "element", "action": "click"}],
                url="https://example.com",
                user_query="click an element",
                session_config=_minimal_session_config(),
                task_processor=tp,
            )
        message = tp.get_task_status("msg-test").get("message", "")
        assert isinstance(message, str)
        assert len(message) > 0

    def test_status_is_completed_or_error(self, make_processor):
        """Terminal status is either 'completed' or 'error' — never left as running."""
        from browser_service.tasks.workflow import process_workflow_task

        tp = make_processor("status-test")
        with self._mock_browser():
            process_workflow_task(
                task_id="status-test",
                elements=[{"id": "e1", "description": "element", "action": "click"}],
                url="https://example.com",
                user_query="find element",
                session_config=_minimal_session_config(),
                task_processor=tp,
            )
        final_status = tp.get_task_status("status-test")["status"]
        assert final_status in ("completed", "error"), f"Unexpected final status: {final_status}"
