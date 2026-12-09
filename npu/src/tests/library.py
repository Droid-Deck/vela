#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later WITH AdditionRef-Vela-Qualcomm-QNN-linking-exception
"""Linux integration test: exercise the built library through its C API and sockets."""

import ctypes
import errno
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time


def wait_for(condition):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("condition did not become true")


def check_library(path, checker):
    library = ctypes.CDLL(str(path.resolve()))
    api = {
        "run_main": (ctypes.c_int, [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]),
        "request_stop": (None, []),
        "set_power_preset": (ctypes.c_int, [ctypes.c_char_p]),
        "is_listening": (ctypes.c_int, []),
        "listening_sockets": (ctypes.c_int, []),
    }
    for name, (result, args) in api.items():
        function = getattr(library, "fsr4npud_" + name)
        function.restype = result
        function.argtypes = args

    def run(*args):
        argv = [os.fsencode(arg) for arg in ("fsr4npud", *args)]
        return library.fsr4npud_run_main(len(argv), (ctypes.c_char_p * (len(argv) + 1))(*argv))

    assert run("--alloc") == 2
    assert run("--alloc", "ahb") == 2
    assert library.fsr4npud_set_power_preset(None) == -errno.EINVAL
    assert library.fsr4npud_set_power_preset(b"max") == -errno.EINVAL
    assert library.fsr4npud_set_power_preset(b"auto") == -errno.ESHUTDOWN
    library.fsr4npud_request_stop()  # A stop while inactive must not poison startup.
    initial_fds = len(os.listdir("/proc/self/fd"))
    name = f"vela-test-{os.getpid()}"
    with tempfile.TemporaryDirectory(prefix="test-library-", dir=".") as work:
        root = Path(work).resolve()
        status = root / "status.json"
        # Fail after the first socket binds. The same name must be usable on retry.
        assert run("--graphs", "a," + "b" * 108, "--graph-dir", root,
                   "--socket-prefix", name, "--alloc", "memfd", "--selfcheck", "off") == 2
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as occupied:
            occupied.bind("\0" + name + "b")
            occupied.listen()
            for n, expected in (("a,b,c", 2), ("a", 1)):
                for graph in ("a", "c"):
                    (root / (graph + ".bin")).write_text("stub 4096 1\n")
                result = []
                worker = threading.Thread(target=lambda: result.append(run(
                    "--graphs", n, "--graph-dir", root, "--socket-prefix", name,
                    "--alloc", "memfd", "--selfcheck", "off", "--diag-dir", root,
                    "--power-corner", "dcvs")), daemon=True)
                worker.start()
                try:
                    wait_for(lambda: library.fsr4npud_is_listening() == 1)
                    assert library.fsr4npud_listening_sockets() == expected
                    assert run() == -errno.EBUSY
                    checker_result = subprocess.run(
                        [str(checker.resolve()), "--name", name + "a", "--runs", "4"],
                        capture_output=True, text=True, timeout=5,
                    )
                    assert checker_result.returncode == 0, checker_result.stderr + checker_result.stdout
                    for mode in (b"eco", b"perf", b"auto"):
                        assert library.fsr4npud_set_power_preset(mode) == 0
                        wait_for(lambda: json.loads(status.read_text())["power_mode"] == mode.decode())
                finally:
                    library.fsr4npud_request_stop()
                    worker.join(5)
                assert not worker.is_alive(), "stop did not wake idle epoll"
                assert result == [0]
                assert not library.fsr4npud_is_listening()
                assert library.fsr4npud_listening_sockets() == 0
    assert len(os.listdir("/proc/self/fd")) == initial_fds, "FDs leaked"
    print("library: restart, partial bind, IPC, presets, epoll stop and FD cleanup passed")


if __name__ == "__main__":
    check_library(Path(sys.argv[1]), Path(sys.argv[2]))
