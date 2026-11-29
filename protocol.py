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

DATA_PACKET, ACK_PACKET = 1, 0
DATA_HEADER = struct.Struct("!BIII")  # type, msg_id, zero-based frag_id, total_frags
ACK_HEADER = struct.Struct("!BII")    # type, msg_id, frag_id


@dataclass
class SendWindow:
    cwnd: float = 8
    pending: deque[tuple[tuple[int, int], bytes]] = field(default_factory=deque)
    # Retain the exact datagram until its individual ACK so it can be retried.
    inflight: dict[tuple[int, int], bytes] = field(default_factory=dict)


def parse_packet(data: bytes):
    """
    ASSUMES THAT LEN WAS ALREADY CHECKED

    parses data bytes and returns:
    Type, Msg ID, Fragment ID
    if Type is data packet, also returns Total Fragments and Payload
    """

    packet_type = int.from_bytes(data[:1], byteorder='big')
    msg_id = int.from_bytes(data[1:5], byteorder='big')
    frag_id = int.from_bytes(data[5:9], byteorder='big')

    if packet_type == ACK_PACKET:
        return packet_type, msg_id, frag_id

    total_frag = int.from_bytes(data[9:13], byteorder='big')
    payload = data[13:]
    return packet_type, msg_id, frag_id, total_frag, payload

def make_packet(p_type, msg, frag, total=None, payload = None):
    """ returns packet based off passed in type"""

    b_type = p_type.to_bytes(1, byteorder='big')
    b_msg = msg.to_bytes(4, byteorder='big')
    b_frag = frag.to_bytes(4, byteorder='big')

    if p_type == ACK_PACKET:
        return b"".join([b_type, b_msg, b_frag])

    b_total = total.to_bytes(4, byteorder='big')
    return b"".join([b_type, b_msg, b_frag,b_total,payload])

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
            header = DATA_HEADER.pack(DATA_PACKET, msg.msg_id, frag_id, total)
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
        if kind != ACK_PACKET or key not in window.inflight:
            return
        del window.inflight[key]
        self._fill_window(addr)


def data_p_assemble(curr_id, waiting, result):
    """ iteratively updating the result if possible based on the waiting fragments"""
    while curr_id in waiting:
        result.extend(waiting[curr_id])
        waiting.pop(curr_id)
        curr_id += 1

    return curr_id, waiting, result

class MyReceiver(Receiver):
    def on_start(self):
        """Once, at the start of the trial."""
        self.curr_frags_left = {}
        self.curr_frag_id = {}
        self.curr_msg = []
        self.waiting_frags = {}
        self.complete = {}

    def on_datagram(self, data, addr):
        """A datagram arrived from the network. You'll need this.

        Call self.deliver(msg_id, payload) when you have a whole message.
        `addr` is where it came from, if you want to reply.
        """

        if not isinstance(data, bytes) or len(data) < DATA_HEADER.size or data[0] != DATA_PACKET:
            return

        p_type, msg_id, frag_id, total_frag, payload = parse_packet(data)

        #initialize state for giving msg
        if msg_id not in self.curr_msg:
            self.curr_msg.append(msg_id)
            self.curr_frags_left[msg_id] = total_frag
            self.curr_frag_id[msg_id] = 0
            self.waiting_frags[msg_id] = {}
            self.complete[msg_id] = bytearray()

        #if the frag_id is not the 'next' fragment nor a previously received fragment, add it to the waiting list to be appended to the result later
        if frag_id > self.curr_frag_id[msg_id] and frag_id not in self.waiting_frags[msg_id]:
            self.waiting_frags[msg_id][frag_id] = payload
            self.curr_frags_left[msg_id] -= 1

        # if it is the 'next' fragment, add it to the result and update vars accordingly. Then, append waiting fragments if possible
        elif frag_id == self.curr_frag_id[msg_id]:
            self.complete[msg_id].extend(payload)
            self.curr_frag_id[msg_id] += 1
            self.curr_frags_left[msg_id] -= 1

            self.curr_frag_id[msg_id], self.waiting_frags[msg_id], self.complete[msg_id] = data_p_assemble(
                self.curr_frag_id[msg_id],
                self.waiting_frags[msg_id],
                self.complete[msg_id])

        #send ack, even for duplicates
        ack_p = make_packet(ACK_PACKET, msg_id, frag_id)
        self.send_datagram(ack_p, addr)

        #if there are no frags left and the msg has not been previously sent, deliver the msg
        if self.curr_frags_left[msg_id] == 0 and not self.delivered(msg_id):
            self.deliver(msg_id, self.complete[msg_id])


    def on_timer(self, name):
        """A timer you set with self.set_timer(name, ...) went off."""

    def on_stop(self):
        """Once, at the end of the trial."""


SENDER, RECEIVER = MySender, MyReceiver
