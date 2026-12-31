# SPDX-License-Identifier: Apache-2.0
"""Isolate the lifetime of one Mooncake registration and blocking READs.

Executed by filename with two inherited descriptors. The engine must only
see virtual addresses from this process, never the parent's mmap address.
"""

import ctypes
import json
import mmap
import os
import signal
import socket
import sys


def main() -> None:
    channel_fd, memory_fd, ip, device, timeout = sys.argv[1:]
    # Also bound a native call if the owner dies while it is pending.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    deadline = int(timeout) + 5
    signal.alarm(deadline)
    with socket.socket(fileno=int(channel_fd)) as channel:
        try:
            from mooncake.engine import TransferEngine

            region = mmap.mmap(int(memory_fd), 0)
            os.close(int(memory_fd))
            address = ctypes.addressof(ctypes.c_char.from_buffer(region))
            engine = TransferEngine()
            if engine.initialize(ip, "P2PHANDSHAKE", "rdma", device) != 0:
                raise RuntimeError("Mooncake initialization failed")
            if engine.register_memory(address, len(region)) != 0:
                raise RuntimeError("Mooncake registration failed")
            channel.sendall(json.dumps([engine.get_rpc_port(), address]).encode())
            signal.alarm(0)
            try:
                while message := channel.recv(4096):
                    endpoint, source, size = json.loads(message)
                    if not 0 < size <= len(region):
                        raise ValueError("Invalid READ size")
                    signal.alarm(deadline)
                    result = engine.batch_transfer_sync_read(
                        endpoint, [address], [source], [size]
                    )
                    signal.alarm(0)
                    channel.sendall(json.dumps(result).encode())
            finally:
                signal.alarm(deadline)
                engine.unregister_memory(address)
        except Exception as exc:
            channel.sendall(json.dumps({"error": type(exc).__name__}).encode())


if __name__ == "__main__":
    main()
