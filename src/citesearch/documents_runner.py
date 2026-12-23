"""The committer task: one asyncio task in the API process that embeds and commits pending documents, one at a time, off the event loop."""

import asyncio
import logging
import time

from citesearch.cache import get_cache_client
from citesearch.config import Settings
from citesearch.documents_commit import Committer
from citesearch.documents_sweep import sweep

logger = logging.getLogger(__name__)
IDLE_CAP_SECONDS = 30  # the longest sleep, so a clock change cannot strand a record
ERROR_PAUSE_SECONDS = 5


class Runner:
    def __init__(self, settings: Settings, committer: Committer | None = None, error_pause: float = ERROR_PAUSE_SECONDS):
        self._settings = settings
        self._committer = committer or Committer(settings)
        self._error_pause = error_pause
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._to_clean: set[str] = set()

    async def start(self) -> None:
        """Sweeps first, so the committer starts from a state that names every row and text. A failed sweep is logged and does not stop the start."""
        self._loop = asyncio.get_running_loop()
        try:
            await asyncio.to_thread(sweep, self._settings, self._committer._state, cache=lambda: get_cache_client(self._settings) if self._settings.serve_mode == "full" else None)
        except Exception as error:
            logger.warning("document sweep failed: %s", type(error).__name__)
        self._task = asyncio.create_task(self._run())

    def wake(self, document_id: str | None = None) -> None:
        """Safe from any thread: tells the task that a record was accepted or withdrawn. A withdrawn id is named so its rows are removed."""
        if self._loop:
            self._loop.call_soon_threadsafe(self._notify, document_id)

    def _notify(self, document_id: str | None) -> None:
        if document_id:
            self._to_clean.add(document_id)
        self._wake.set()

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _clean_rows(self) -> None:
        """Removes the rows of ids a DELETE named. A failure is logged and the sweep at the next start repeats it."""
        ids, self._to_clean = self._to_clean, set()
        if not ids:
            return
        try:
            await asyncio.to_thread(self._committer.clean, *ids)
        except Exception as error:
            logger.warning("document row clean-up failed: %s", type(error).__name__)

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            await self._clean_rows()
            try:
                result = await asyncio.to_thread(self._committer.commit_next)
            except Exception as error:
                logger.warning("document committer error: %s", type(error).__name__)
                await asyncio.sleep(self._error_pause)
                continue
            if result:
                continue
            due = self._committer.next_due_at()
            timeout = IDLE_CAP_SECONDS if due is None else min(max(due - time.time(), 0), IDLE_CAP_SECONDS)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout)
            except TimeoutError:
                pass
