"""DCRT, the team's data center transport protocol.

    make run SCENARIO=datacenter

What the base class gives you, on both Sender and Receiver:

    self.send_datagram(data, to=None)   put bytes on the wire, at most 1472 of
                                        them. `to` is a peer name or an address;
                                        it can be left out when there is only
                                        one peer
    self.set_timer(name, delay_s)       call on_timer(name) after delay_s.
                                        setting it again replaces it
    self.cancel_timer(name)
    self.timer_pending(name)
    self.now()                          seconds since the trial started
    self.peers                          peer name -> address
    self.log(*parts)                    a line in runs/<run>/<host>.log
    self.stop()                         leave the event loop

Receiver only:

    self.deliver(msg_id, payload)       hand a complete message to the
                                        application. only correct bytes count
    self.delivered(msg_id)              True if that message already counted

Set SCENARIO below to the scenario you chose; the Gradescope autograder
refuses a protocol.py without it.

Every byte you send is counted, headers included, so overhead can be measured
example/baseline_stopwait/protocol.py shows a simple example protocol
transportlab/api.py has relevant functions.
"""

from __future__ import annotations

import struct
from collections import deque
from dataclasses import dataclass, field

from transportlab.api import AppMessage, Receiver, Sender

SCENARIO = "datacenter"

DATA, ACK = 0, 1
DATA_HEADER = struct.Struct("!BIII")  # type, msg_id, zero-based frag_id, total_frags
ACK_HEADER = struct.Struct("!BII")    # type, msg_id, frag_id


@dataclass
class SendWindow:
    cwnd: float = 8
    pending: deque[tuple[tuple[int, int], bytes]] = field(default_factory=deque)
    # Retain the exact datagram until its individual ACK so it can be retried.
    inflight: dict[tuple[int, int], bytes] = field(default_factory=dict)


class MySender(Sender):
    def on_start(self):
        self.windows = {addr: SendWindow() for addr in self.peers.values()}

    def on_app_data(self, msg: AppMessage):
        addr = self.peer(msg.dst)
        window = self.windows[addr]
        payload = msg.payload
        capacity = self.max_datagram - DATA_HEADER.size
        total = max(1, (len(payload) + capacity - 1) // capacity)
        for frag_id in range(total):
            start = frag_id * capacity
            header = DATA_HEADER.pack(DATA, msg.msg_id, frag_id, total)
            packet = header + payload[start:start + capacity]
            window.pending.append(((msg.msg_id, frag_id), packet))
        self._fill_window(addr)

    def _fill_window(self, addr):
        window = self.windows[addr]
        while window.pending and len(window.inflight) < int(window.cwnd):
            key, packet = window.pending.popleft()
            window.inflight[key] = packet
            self.send_datagram(packet, to=addr)

    def on_datagram(self, data, addr):
        if len(data) != ACK_HEADER.size or addr not in self.windows:
            return
        kind, msg_id, frag_id = ACK_HEADER.unpack(data)
        window = self.windows[addr]
        key = (msg_id, frag_id)
        if kind != ACK or key not in window.inflight:
            return
        del window.inflight[key]
        self._fill_window(addr)


class MyReceiver(Receiver):
    def on_start(self):
        """Once, at the start of the trial."""

    def on_datagram(self, data, addr):
        """A datagram arrived from the network. You'll need this.

        Call self.deliver(msg_id, payload) when you have a whole message.
        `addr` is where it came from, if you want to reply.
        """

    def on_timer(self, name):
        """A timer you set with self.set_timer(name, ...) went off."""

    def on_stop(self):
        """Once, at the end of the trial."""


SENDER, RECEIVER = MySender, MyReceiver
