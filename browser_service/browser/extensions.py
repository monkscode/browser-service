"""One run at a time unpacks browser-use's browser extensions (ad blocker, cookie banners).

browser-use 0.13.7 looks after them at every browser start: an extension without a manifest.json in its folder
is deleted and unpacked again, without a lock. Runs that start together on an empty folder (a fresh container)
delete each other's files, and what is missing stays missing: the folder then counts as unpacked.

Referenced by: browser_service/tasks/workflow.py (before the browser session is made).
Depends on: browser-use's BrowserProfile._ensure_default_extensions_downloaded
(tests/test_browser/test_extensions.py goes red on a bump that changes it).
"""

import functools
import logging
import threading

logger = logging.getLogger(__name__)

_UNPACK = "_ensure_default_extensions_downloaded"
# All runs are threads of one process. Re-entrant: two first runs may both wrap the method.
_LOCK = threading.RLock()
# browser-use downloads without a timeout, and a browser start is given up after 30 s: a run that waited this long
# starts without the extensions, as the folder is still being written, and keeps 20 s for the browser itself.
_WAIT_S = 10.0


def unpack_extensions_one_at_a_time() -> None:
    """Put one lock around browser-use's unpacking, for the whole process; a second call changes nothing."""
    from browser_use.browser.profile import BrowserProfile

    unpack = getattr(BrowserProfile, _UNPACK, None)
    if unpack is None:
        logger.warning(
            "browser-use has changed, runs that start together may unpack its extensions at once "
            "(signal: extensions-unlocked)"
        )
        return
    if getattr(unpack, "_one_at_a_time", False):
        return

    @functools.wraps(unpack)
    def one_at_a_time(self):
        if not _LOCK.acquire(timeout=_WAIT_S):
            logger.warning(
                f"another run still unpacks the browser extensions after {_WAIT_S:.0f}s, this run starts without "
                "them (signal: extensions-skipped)"
            )
            return []
        try:
            return unpack(self)
        finally:
            _LOCK.release()

    setattr(one_at_a_time, "_one_at_a_time", True)
    setattr(BrowserProfile, _UNPACK, one_at_a_time)
