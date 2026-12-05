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


class PauseTests(unittest.IsolatedAsyncioTestCase):
    async def test_paused_reader_early_exits_even_forced(self):
        s = schedule.ModelScheduler.__new__(schedule.ModelScheduler)
        s.installation_store = Store(True)
        for force in (False, True):
            self.assertEqual(await s.read_sessions(force=force, practice=True), 0)

    async def test_paused_nondream_review_early_exits_even_forced(self):
        s = schedule.ModelScheduler.__new__(schedule.ModelScheduler)
        s.installation_store = Store(True)
        self.assertEqual(await s.review_replies(force=True), 0)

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
            self.assertEqual(await s.read_sessions(force=True, practice=True), 0)

    async def test_reader_still_idle_stops_on_pause_without_traffic(self):
        store = Store(False)
        s = schedule.ModelScheduler.__new__(schedule.ModelScheduler)
        s.installation_store = store
        s.last_traffic = 123
        s.traffic_revision = 17
        s.process = None
        s.in_flight = {}
        store.scoped = lambda model: SimpleNamespace(
            version=lambda: {"id": "base", "identifier": "inkling"}
        )
        s.installation_config = SimpleNamespace(
            upstream="mlx",
            server_source_url="",
            upstream_url="http://127.0.0.1:0/v1",
            server_owned=False,
        )

        async def listing():
            return None

        s.loaded_identifiers = listing
        s.serving_endpoint = lambda *args: ("http://127.0.0.1:0/v1", "inkling")
        r = await s.reader_for("inkling")
        try:
            self.assertTrue(r.still_idle())
            store.values["paused"] = True
            self.assertFalse(r.still_idle())
            self.assertEqual(s.last_traffic, 123)
            self.assertEqual(s.traffic_revision, 17)
        finally:
            await r.close()

    async def test_pause_during_endpoint_probe_does_not_restart_server(self):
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
        restart.assert_not_called()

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

    async def test_api_pause_cancels_only_owned_background_and_preserves_foreground(
        self,
    ):
        store = Store(False)
        event = asyncio.Event()
        background = [asyncio.create_task(event.wait()) for _ in range(3)]
        foreground = asyncio.create_task(event.wait())
        s = SimpleNamespace(
            reading_task=background[0],
            review_task=background[1],
            dream_task=background[2],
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
            # Only the owned background reading and review are cancelled; a
            # pressed Dream (dream_task) is left alone — it stops itself on
            # the next paused check instead of vanishing without a note.
            self.assertTrue(background[0].cancelled())
            self.assertTrue(background[1].cancelled())
            self.assertFalse(background[2].cancelled())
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
