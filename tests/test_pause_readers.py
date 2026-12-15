"""CPU/ASGI-only pause regressions: no live DB, ports, model or GPU."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from starlette.applications import Starlette

from songe import api, schedule


class Store:
    def __init__(self, paused=False):
        self.values = {
            "paused": paused,
            "installation_id": "offline-test",
            "night4": {"status": "interrupted", "checkpoint": "preserved"},
        }
        self.writes = []

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value
        self.writes.append((key, value))

    def event(self, *args, **kwargs):
        pass


class PauseTests(unittest.IsolatedAsyncioTestCase):
    async def test_paused_background_reader_early_exits_while_forced_dream_continues(
        self,
    ):
        s = schedule.ModelScheduler.__new__(schedule.ModelScheduler)
        s.installation_store = Store(True)
        s.installation_config = SimpleNamespace(learning="dreams")
        s.process = None
        s.in_flight = {}
        # Background idle reading stops immediately when paused.
        self.assertEqual(await s.read_sessions(force=False, practice=True), 0)
        # A pressed Dream (force=True) is not silently dropped when paused:
        # it reaches its normal flow (and finishes with its note/state intact).
        s.platform = SimpleNamespace(
            memory=lambda: SimpleNamespace(pressure="critical")
        )
        # Reaches memory check instead of exiting at the paused guard.
        called = []
        s.platform = SimpleNamespace(
            memory=lambda: (
                called.append(True),
                SimpleNamespace(pressure="critical"),
            )[1]
        )
        self.assertEqual(await s.read_sessions(force=True, practice=True), 0)
        self.assertEqual(called, [True])

    async def test_paused_nondream_background_review_early_exits(self):
        s = schedule.ModelScheduler.__new__(schedule.ModelScheduler)
        s.installation_store = Store(True)
        self.assertEqual(await s.review_replies(force=False), 0)

    async def test_paused_after_memory_await_does_not_prepare_next_model(self):
        from songe.models import registry

        store = Store(False)
        s = schedule.ModelScheduler.__new__(schedule.ModelScheduler)
        s.installation_store = store
        s.installation_config = SimpleNamespace(learning="dreams")
        s.process = None
        s.in_flight = {}

        def memory():
            store.values["paused"] = True
            return SimpleNamespace(pressure="normal")

        s.platform = SimpleNamespace(memory=memory)

        async def listing():
            return None

        s.loaded_identifiers = listing
        with patch.object(
            registry, "entries", return_value=[{"id": "inkling", "enabled": True}]
        ):
            self.assertEqual(await s.read_sessions(force=False, practice=True), 0)

    async def test_tick_skips_idle_reading_when_paused_and_resumes_when_unpaused(self):
        from unittest.mock import AsyncMock

        store = Store(True)
        store.values["requested_sleep"] = True
        store.values["requested_model"] = "m"
        store.traffic_times = lambda limit: []
        store.scoped = lambda model: SimpleNamespace(get=lambda *a, **k: None)
        s = schedule.ModelScheduler.__new__(schedule.ModelScheduler)
        s.returning = False
        s.process = None
        s.in_flight = {}
        s.last_traffic = 0.0
        s.installation_store = store
        s.store = store
        s.installation_config = SimpleNamespace(
            calibration_available=False,
            idle_history_limit=10,
            idle_read_seconds=0.0,
            quick_quiet_seconds=0.0,
            deep_quiet_seconds=0.0,
            idle_default_seconds=0.0,
            idle_history_min=1,
            idle_tail_min=1,
            idle_survival_probability=0.8,
            slice_default_seconds=60.0,
            slice_max_seconds=1800.0,
            calibrated_step_seconds=0.0,
            calibrated_score_seconds=0.0,
        )
        s.config = s.installation_config
        s.sync_served_contexts = AsyncMock()
        s.tidy_recordings = AsyncMock()
        s.review_replies = AsyncMock(return_value=0)
        s.read_sessions = AsyncMock(return_value=0)
        s.discover_models = AsyncMock()
        s.reading_busy = lambda: True  # Stop right after read_sessions on resume.
        s.idle_wait = lambda gaps: 0.0
        s.deep_underway = lambda req: False
        s.deep_quiet = lambda: 0.0

        await s.tick()
        self.assertEqual(s.reason, "Paused")
        s.read_sessions.assert_not_awaited()
        s.review_replies.assert_not_awaited()

        # Once resumed, tick picks the armed pressed Dream back up.
        store.values["paused"] = False
        await s.tick()
        s.read_sessions.assert_awaited_once_with(practice=True, only="m")

    async def test_pause_does_not_change_own_calls_endpoint_restart(self):
        from unittest.mock import AsyncMock

        store = Store(False)
        s = schedule.ModelScheduler.__new__(schedule.ModelScheduler)
        s.installation_store = store
        s.installation_config = SimpleNamespace(
            server_owned=True,
            server_source_url="http://user/v1",
            upstream_url="http://owned/v1",
        )
        s.serving_endpoint = lambda *args: ("http://user/v1", "model")
        restart = AsyncMock()
        s.upstream = SimpleNamespace(owns_server=lambda: False, restart=restart)

        def answers(url):
            store.values["paused"] = True
            return False

        with patch.object(schedule, "answers", answers):
            url, served = await s.own_calls_endpoint({"id": "base"}, "model")
        self.assertEqual(url, "http://owned/v1")
        # Paused is not special here (as on main): a dead user server is
        # restarted the same way, so background gating stays in tick(),
        # read_sessions and review_replies.
        restart.assert_awaited_once_with({"id": "base"})

    async def control(self, store, scheduler, action):
        app = Starlette(routes=api.api_routes(SimpleNamespace(), store, scheduler))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 123)),
            base_url="http://127.0.0.1",
        ) as c:
            return await c.post(
                "/api/control",
                json={"action": action},
                headers={"x-songe-installation": "offline-test"},
            )

    async def test_api_pause_cancels_idle_background_and_preserves_foreground(
        self,
    ):
        store = Store(False)
        event = asyncio.Event()
        background = [asyncio.create_task(event.wait()) for _ in range(2)]
        foreground = asyncio.create_task(event.wait())
        s = SimpleNamespace(
            reading_task=background[0],
            review_task=background[1],
            dream_task=None,
            foreground_task=foreground,
            in_flight={"live": 1},
            last_traffic=123,
            traffic_revision=17,
            interrupt=Mock(),
            traffic=Mock(side_effect=AssertionError("fabricated traffic")),
        )
        try:
            response = await self.control(store, s, "pause")
            self.assertEqual(response.status_code, 200)
            await asyncio.sleep(0)
            self.assertTrue(background[0].cancelled())
            self.assertTrue(background[1].cancelled())
            self.assertFalse(foreground.done())
            self.assertEqual(s.in_flight, {"live": 1})
            self.assertEqual(s.last_traffic, 123)
            self.assertEqual(s.traffic_revision, 17)
            s.interrupt.assert_called_once_with("paused")
            s.traffic.assert_not_called()
            self.assertEqual(store.writes, [("paused", True)])
            self.assertEqual(
                store.get("night4"),
                {"status": "interrupted", "checkpoint": "preserved"},
            )
        finally:
            for t in [*background, foreground]:
                t.cancel()
            await asyncio.gather(*background, foreground, return_exceptions=True)

    async def test_api_pause_does_not_cancel_active_pressed_dream_or_its_reader(
        self,
    ):
        store = Store(False)
        event = asyncio.Event()
        reading_task = asyncio.create_task(event.wait())
        dream_task = asyncio.create_task(event.wait())
        s = SimpleNamespace(
            reading_task=reading_task,
            review_task=None,
            dream_task=dream_task,
            interrupt=Mock(),
        )
        try:
            response = await self.control(store, s, "pause")
            self.assertEqual(response.status_code, 200)
            await asyncio.sleep(0)
            # Active pressed Dream and the reader task it awaits stay alive so
            # the Dream finishes cleanly instead of vanishing without a note.
            self.assertFalse(dream_task.cancelled())
            self.assertFalse(reading_task.cancelled())
            s.interrupt.assert_called_once_with("paused")
        finally:
            for t in (reading_task, dream_task):
                t.cancel()
            await asyncio.gather(reading_task, dream_task, return_exceptions=True)

    async def test_resume_does_not_cancel_tasks_or_interrupt(self):
        store = Store(True)
        event = asyncio.Event()
        background = [asyncio.create_task(event.wait()) for _ in range(3)]
        s = SimpleNamespace(
            reading_task=background[0],
            review_task=background[1],
            dream_task=background[2],
            interrupt=Mock(),
        )
        try:
            response = await self.control(store, s, "resume")
            self.assertEqual(response.status_code, 200)
            await asyncio.sleep(0)
            self.assertTrue(all(not t.done() for t in background))
            s.interrupt.assert_not_called()
            self.assertFalse(store.get("paused"))
        finally:
            for t in background:
                t.cancel()
            await asyncio.gather(*background, return_exceptions=True)

    async def test_pause_skips_current_and_finished_tasks(self):
        store = Store()
        done = asyncio.create_task(asyncio.sleep(0))
        await done
        s = SimpleNamespace(
            reading_task=asyncio.current_task(),
            review_task=done,
            dream_task=None,
            interrupt=Mock(),
        )
        response = await self.control(store, s, "pause")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(asyncio.current_task().cancelling())
        s.interrupt.assert_called_once_with("paused")


if __name__ == "__main__":
    unittest.main(verbosity=2)
