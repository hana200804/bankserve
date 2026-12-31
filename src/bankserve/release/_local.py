"""Filesystem operations shared by the local release commands."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from bankserve.contracts import Bundle, load_bundle


@contextmanager
def lock(path: Path):
    # An OS lock is released even if the command is interrupted or killed.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import errno
            import msvcrt

            # msvcrt can lock past EOF; LK_LOCK gives up with EDEADLK after ~10 s, so keep waiting.
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EDEADLK:
                        raise
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def publish_bundle(staged: Path, target: Path, sha256: str) -> Bundle:
    bundle = load_bundle(staged, expected_sha256=sha256)
    with lock(target.parent / ".bundle.lock"):
        if not target.exists() and not target.is_symlink():
            staged.rename(target)
    return load_bundle(target, expected_sha256=bundle.sha256)


def write_atomic(path: Path, data: bytes) -> None:
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as work:
        staged = Path(work) / path.name
        with staged.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        staged.replace(path)
