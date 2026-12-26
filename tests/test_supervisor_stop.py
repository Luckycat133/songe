import asyncio
import sys
from types import SimpleNamespace
from unittest import mock

import songe.upstream.supervisor as sup


def test_llama_server_stop_bounds_post_kill_descendant_wait():
    class DummyProc:
        def __init__(self):
            self.pid = 99999
            self.returncode = None

        async def wait(self):
            self.returncode = 0
            return 0

    class DummyChild:
        def __init__(self, pid):
            self.pid = pid

    wait_calls = []
    wait_for_timeouts = []
    real_wait_for = asyncio.wait_for

    def fake_wait_procs(procs, timeout=None):
        wait_calls.append(timeout)
        return ([], procs)

    async def fake_wait_for(coro, timeout):
        wait_for_timeouts.append(timeout)
        if len(wait_for_timeouts) == 1:
            coro.close()
            raise TimeoutError("grace expired")
        # Use a short deterministic deadline via the real wait_for to exercise
        # cancellation/timeout handling without wall-clock flakiness.
        try:
            return await real_wait_for(coro, timeout=0.01)
        except TimeoutError:
            return None

    fake_psutil = SimpleNamespace(
        NoSuchProcess=Exception,
        Process=lambda pid: SimpleNamespace(children=lambda recursive=True: [DummyChild(100001)]),
        wait_procs=fake_wait_procs,
    )

    server = sup.LlamaServer(
        SimpleNamespace(guard_grace_seconds=0.05, upstream="llamacpp"), None
    )
    server.platform = SimpleNamespace(name="darwin")
    proc = DummyProc()
    server.process = proc

    async def run():
        with mock.patch.dict(sys.modules, {"psutil": fake_psutil}), \
             mock.patch.object(sup, "terminate") as term_mock, \
             mock.patch.object(sup, "kill") as kill_mock, \
             mock.patch.object(sup.asyncio, "wait_for", side_effect=fake_wait_for):
            await server.stop()
            term_mock.assert_called_once_with(proc)
            kill_mock.assert_called_once_with(proc)
            assert wait_for_timeouts == [0.05, 1.0]
            assert wait_calls == [1.0]
            assert server.process is None

    asyncio.run(run())
