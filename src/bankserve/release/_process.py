"""Start and stop a local server identified by its PID and creation time."""

import os
import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


def start(args: list[str], env: dict[str, str]) -> subprocess.Popen:
    options = {"start_new_session": True}
    if os.name == "nt":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        # Keep the server's console separate from the CLI and its lifetime.
        options = {"creationflags": subprocess.CREATE_NEW_CONSOLE, "startupinfo": startup}
    return subprocess.Popen(
        [sys.executable, "-m", "bankserve.api.server", *args],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **options,
    )


def _windows_handle(pid: int, *, terminate: bool = False):
    import _winapi

    access = _winapi.SYNCHRONIZE | 0x1000  # PROCESS_QUERY_LIMITED_INFORMATION
    if terminate:
        access |= 0x0001  # PROCESS_TERMINATE
    try:
        return _winapi.OpenProcess(access, False, pid)
    except OSError as exc:
        if exc.winerror == 87:  # ERROR_INVALID_PARAMETER: the PID no longer exists
            return None
        # Only on read probes: a reused PID may belong to a privileged process.
        if not terminate and exc.winerror == 5:
            return None
        raise


def _windows_stamp(handle: int) -> int | None:
    import _winapi
    import ctypes
    from ctypes import wintypes

    if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0:
        return None
    created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
    if not ctypes.windll.kernel32.GetProcessTimes(
        wintypes.HANDLE(handle), *(ctypes.byref(value) for value in (created, exited, kernel, user))
    ):
        raise ctypes.WinError()
    return (created.dwHighDateTime << 32) | created.dwLowDateTime


def stamp(pid: int) -> int | None:
    if pid <= 0:
        raise ValueError("invalid service PID")
    if os.name == "nt":
        import _winapi

        handle = _windows_handle(pid)
        if handle is None:
            return None
        try:
            return _windows_stamp(handle)
        finally:
            _winapi.CloseHandle(handle)
    try:
        # The command field can contain whitespace and parentheses.
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] == b"Z" else int(fields[19])


def _stop_windows(pid: int, created: int) -> None:
    import _winapi

    handle = _windows_handle(pid, terminate=True)
    if handle is None:
        return
    try:
        # Keep the process handle open until after signaling so its PID cannot be recycled.
        if _windows_stamp(handle) != created:
            return
        try:
            sender = subprocess.run(
                [sys.executable, "-m", "bankserve.release._process", str(pid)],
                creationflags=subprocess.DETACHED_PROCESS,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
            if sender.returncode in (0, 3):
                if _winapi.WaitForSingleObject(handle, 5000) == _winapi.WAIT_OBJECT_0:
                    return
        except (OSError, subprocess.TimeoutExpired):
            pass
        if _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_OBJECT_0:
            _winapi.TerminateProcess(handle, 1)
            if _winapi.WaitForSingleObject(handle, 5000) != _winapi.WAIT_OBJECT_0:
                raise TimeoutError("local server did not exit")
    finally:
        _winapi.CloseHandle(handle)


def stop(pid: int, created: int) -> None:
    if os.name == "nt":
        _stop_windows(pid, created)
        return
    import select

    try:
        handle = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        if stamp(pid) != created:
            return
        poller = select.poll()
        poller.register(handle, select.POLLIN)
        signal.pidfd_send_signal(handle, signal.SIGTERM)
        if not poller.poll(5000):
            signal.pidfd_send_signal(handle, signal.SIGKILL)
            if not poller.poll(5000):
                raise TimeoutError("local server did not exit")
    except ProcessLookupError:
        pass
    finally:
        os.close(handle)


def stop_child(child: subprocess.Popen) -> None:
    try:
        if child.poll() is None and (created := stamp(child.pid)) is not None:
            stop(child.pid, created)
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)


def _break_console(pid: int) -> None:
    import _winapi
    import ctypes
    from ctypes import wintypes

    # A short-lived sender can attach without changing the calling CLI's console.
    kernel32 = ctypes.windll.kernel32
    kernel32.FreeConsole()
    if not kernel32.AttachConsole(pid):
        raise ctypes.WinError()

    def console_pids() -> set[int]:
        processes = (wintypes.DWORD * 16)()
        count = kernel32.GetConsoleProcessList(processes, len(processes))
        if not 0 < count <= len(processes):
            raise RuntimeError("unexpected server console process count")
        return set(processes[:count]) - {os.getpid()}

    # Attaching resets the handler table, and the broadcast also reaches the sender.
    handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
    ignore_break = handler_type(lambda event: event == signal.CTRL_BREAK_EVENT)
    if not kernel32.SetConsoleCtrlHandler(ignore_break, True):
        raise ctypes.WinError()
    # In a Windows venv, the launcher PID can exit while the interpreter drains the API.
    with ExitStack() as handles:
        targets = {}
        for member in console_pids():
            handle = _windows_handle(member, terminate=True)
            if handle is not None:
                handles.callback(_winapi.CloseHandle, handle)
                targets[member] = handle
        if not targets:
            return
        if not kernel32.GenerateConsoleCtrlEvent(signal.CTRL_BREAK_EVENT, 0):
            raise ctypes.WinError()
        if _winapi.WaitForMultipleObjects(list(targets.values()), True, 5000) == _winapi.WAIT_TIMEOUT:
            for member in console_pids() & targets.keys():
                handle = targets[member]
                if _winapi.WaitForSingleObject(handle, 0) != _winapi.WAIT_OBJECT_0:
                    _winapi.TerminateProcess(handle, 1)
            if _winapi.WaitForMultipleObjects(list(targets.values()), True, 5000) == _winapi.WAIT_TIMEOUT:
                raise TimeoutError("server console processes did not exit")


if __name__ == "__main__":
    _break_console(int(sys.argv[1]))
