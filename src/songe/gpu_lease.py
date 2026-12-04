"""Optional cooperating-process GPU lease. No process discovery or signalling."""
import asyncio
import fcntl
import os
from pathlib import Path
import stat


class GPULease:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_absolute():
            raise ValueError("GPU lease path must be absolute")
        self.fd = None

    async def acquire(self, *, shared=False, timeout=None):
        if self.fd is not None:
            return
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.path, flags, 0o600)
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) & 0o077):
            os.close(fd)
            raise ValueError("GPU lease must be a private regular file owned by this user")
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        deadline = None if timeout is None else asyncio.get_running_loop().time() + timeout
        try:
            while True:
                try:
                    fcntl.flock(fd, mode | fcntl.LOCK_NB)
                    self.fd = fd
                    return
                except BlockingIOError:
                    if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError("GPU lease is held by another cooperating process")
                    await asyncio.sleep(0.05)
        finally:
            if self.fd != fd:
                os.close(fd)

    def release(self):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None
