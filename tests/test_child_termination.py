"""The owned group leader remains waitable while workers handle termination."""

import asyncio
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace

import psutil
import pytest

from songe.memory import kill, owned_command, process_options, terminate
from songe.upstream.mlx import MLX

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX group termination")

WORKER = """
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

mode, target = sys.argv[1:]
ready = Path(target)
stop = threading.Event()
if mode == 'graceful':
    def finish(*_):
        ready.with_suffix('.checkpoint').touch()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, finish)
elif mode in ('thread', 'ignore'):
    def finish(*_):
        ready.with_suffix('.term').touch()
        stop.set()
    signal.signal(signal.SIGTERM, finish)
    threading.Thread(target=lambda: time.sleep(120)).start()

pids = [os.getpid()]
if mode in ('thread', 'ignore'):
    descendant_ready = ready.with_suffix('.descendant')
    command = '''import os,signal,sys,time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(120)
'''
    child = subprocess.Popen([sys.executable, '-c', command, str(descendant_ready)])
    while not descendant_ready.exists():
        time.sleep(.01)
    pids.append(child.pid)
ready.with_suffix('.tmp').write_text(json.dumps(pids))
ready.with_suffix('.tmp').replace(ready)
if mode == 'normal':
    raise SystemExit(7)
if mode == 'thread':
    stop.wait()  # Main returns after TERM; the non-daemon thread keeps it alive.
else:
    time.sleep(120)
"""


async def until(predicate):
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.01)


def alive(pid):
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@asynccontextmanager
async def worker(tmp_path, mode, *, parent=None):
    ready = tmp_path / 'ready'
    argv = owned_command([sys.executable, '-c', WORKER, mode, str(ready)])
    if parent is not None:
        # Parent identity is still obtained through the official helper.
        from songe.child import ParentProcess

        with ParentProcess(parent.pid) as identity:
            argv[argv.index('--parent-pid') + 1] = str(parent.pid)
            argv[argv.index('--parent-start') + 1] = identity.handle.birth
    process = await asyncio.create_subprocess_exec(
        *argv,
        **process_options(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pids = []
    try:
        await until(ready.exists)
        pids = json.loads(ready.read_text())
        yield process, pids, ready
    finally:
        # Only this fixture's newly created session/group is ever signalled.
        kill(process)
        await asyncio.wait_for(process.wait(), 5)
        await until(lambda: all(not alive(pid) for pid in pids))


async def test_owned_worker_normal_exit_code_is_preserved(tmp_path):
    async with worker(tmp_path, 'normal') as (process, pids, _):
        assert await asyncio.wait_for(process.wait(), 5) == 7
        assert all(not alive(pid) for pid in pids)


async def test_exec_worker_keeps_default_term_behavior(tmp_path):
    async with worker(tmp_path, 'default') as (process, pids, _):
        terminate(process)
        # Using SIG_IGN in the wrapper would survive exec and hang this worker.
        assert await asyncio.wait_for(process.wait(), 5) != 0
        await until(lambda: all(not alive(pid) for pid in pids))


async def test_worker_receives_term_and_finishes_checkpoint(tmp_path):
    async with worker(tmp_path, 'graceful') as (process, _, ready):
        terminate(process)
        assert await asyncio.wait_for(process.wait(), 5) == 0
        assert ready.with_suffix('.checkpoint').exists()


@pytest.mark.parametrize('mode', ['thread', 'ignore'])
async def test_group_leader_waits_for_worker_then_kill_reaches_all_descendants(tmp_path, mode):
    async with worker(tmp_path, mode) as (process, pids, ready):
        terminate(process)
        await until(lambda: ready.with_suffix('.term').exists())
        await asyncio.sleep(0.15)
        assert process.returncode is None
        assert all(alive(pid) for pid in pids)
        kill(process)
        assert await asyncio.wait_for(process.wait(), 5) < 0
        await until(lambda: all(not alive(pid) for pid in pids))


async def test_real_mlx_close_escalates_while_worker_thread_is_still_alive(tmp_path):
    async with worker(tmp_path, 'thread') as (process, pids, _):
        upstream = object.__new__(MLX)
        upstream.process = process
        upstream.watchdog = upstream.guard_task = None
        upstream.finished = SimpleNamespace(set=lambda: None)
        await asyncio.wait_for(upstream.close(), 8)
        assert process.returncode < 0
        await until(lambda: all(not alive(pid) for pid in pids))


async def test_parent_death_still_kills_group_after_term(tmp_path):
    owner = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
    try:
        async with worker(tmp_path, 'thread', parent=owner) as (process, pids, ready):
            terminate(process)
            await until(lambda: ready.with_suffix('.term').exists())
            owner.terminate()
            await asyncio.to_thread(owner.wait, 5)
            assert await asyncio.wait_for(process.wait(), 5) < 0
            await until(lambda: all(not alive(pid) for pid in pids))
    finally:
        if owner.poll() is None:
            owner.kill()
        await asyncio.to_thread(owner.wait, 5)
