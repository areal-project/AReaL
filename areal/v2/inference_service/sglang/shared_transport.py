# SPDX-License-Identifier: Apache-2.0
"""Authenticated scheduler ↔ frontend sockets for one elastic replica."""

import json
import os
from pathlib import Path

import zmq
import zmq.asyncio
from zmq.auth.thread import ThreadAuthenticator

PORT_FIELDS = ("scheduler_input_ipc_name", "tokenizer_ipc_name", "detokenizer_ipc_name")


class FrontendChannels:
    def __init__(self, host, client_key):
        self.ctx = zmq.asyncio.Context()
        self.auth = ThreadAuthenticator(zmq.Context.shadow(self.ctx.underlying))
        self.auth.start()

        class AllowedPeer:
            def callback(self, domain, key):
                return key == client_key.encode()

        self.auth.configure_curve_callback(
            domain="replica", credentials_provider=AllowedPeer()
        )
        self.sockets = {}
        self.addresses = {}
        public, secret = zmq.curve_keypair()
        self.server_key = public.decode()
        try:
            for name, kind in zip(
                PORT_FIELDS, (zmq.PUSH, zmq.PULL, zmq.PULL), strict=True
            ):
                sock = self.ctx.socket(kind)
                self.sockets[name] = sock
                sock.curve_publickey, sock.curve_secretkey = public, secret
                sock.curve_server = True
                sock.zap_domain = b"replica"
                address = f"tcp://[{host}]" if ":" in host else f"tcp://{host}"
                sock.ipv6 = ":" in host
                port = sock.bind_to_random_port(address)
                self.addresses[name] = f"{address}:{port}"
        except BaseException:
            self.close()
            raise

    def close(self):
        self.auth.stop()
        self.ctx.destroy(linger=0)


def connect_scheduler(port_args):
    """Override only the three sockets belonging to the authenticated frontend."""
    from sglang.srt.managers.scheduler_components import ipc_channels

    root = Path(os.environ["AREAL_FRONT_GROUP"])
    channel = json.loads((root / "channels.json").read_text())
    for field, address in channel["addresses"].items():
        setattr(port_args, field, address)
    original = ipc_channels.get_zmq_socket

    def connect(ctx, kind, address, bind, *args, **kwargs):
        if address not in channel["addresses"].values():
            return original(ctx, kind, address, bind, *args, **kwargs)
        if bind:
            raise ValueError("Scheduler must connect to its frontend")
        sock = ctx.socket(kind)
        sock.ipv6 = address.startswith("tcp://[")
        sock.curve_publickey = channel["client_key"].encode()
        sock.curve_secretkey = (root / "client.secret").read_bytes()
        sock.curve_serverkey = channel["server_key"].encode()
        sock.connect(address)
        return sock

    ipc_channels.get_zmq_socket = connect
