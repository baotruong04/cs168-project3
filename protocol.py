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


# Retransmission tuning (simulated seconds; the sim runs 100x slower than the
# real network, so base RTT is 80-100 ms here).
INITIAL_RTO = 0.3        # before any RTT sample, ~3x the inter-rack RTT
MIN_RTO = 0.15
MAX_RTO = 2.0
MAX_BACKOFF = 16         # cap on the exponential backoff multiplier
RTO_ALPHA, RTO_BETA, RTO_K = 1 / 8, 1 / 4, 4   # RFC 6298 constants
# Fast retransmit: resend a fragment once this many fragments sent after it
# have been ACKed. 0 disables it.
FAST_RETX_THRESHOLD = 3


@dataclass
class SendWindow:
    cwnd: float = 8
    pending: deque[tuple[tuple[int, int], bytes]] = field(default_factory=deque)
    # Retain the exact datagram until its individual ACK so it can be retried.
    inflight: dict[tuple[int, int], bytes] = field(default_factory=dict)
    # Per in-flight fragment: when it was last (re)sent and its send-order
    # number, used for RTO deadlines and for fast retransmit.
    sent_at: dict[tuple[int, int], float] = field(default_factory=dict)
    send_seq: dict[tuple[int, int], int] = field(default_factory=dict)
    later_acks: dict[tuple[int, int], int] = field(default_factory=dict)
    retransmitted: set[tuple[int, int]] = field(default_factory=set)
    next_seq: int = 0
    # RTT estimate (RFC 6298) and timeout state.
    srtt: float | None = None
    rttvar: float = 0.0
    rto: float = INITIAL_RTO
    backoff: int = 1
    timer_armed: bool = False

    def current_rto(self) -> float:
        return min(MAX_RTO, self.rto * self.backoff)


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
        self.timer_addrs = {self._timer_name(addr): addr for addr in self.windows}

    @staticmethod
    def _timer_name(addr):
        return f"rto:{addr[0]}:{addr[1]}"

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
            self._transmit(addr, key)

    def _transmit(self, addr, key):
        """(Re)send one in-flight fragment and stamp it for RTO / fast retx."""
        window = self.windows[addr]
        window.sent_at[key] = self.now()
        window.send_seq[key] = window.next_seq
        window.next_seq += 1
        window.later_acks[key] = 0
        self.send_datagram(window.inflight[key], to=addr)
        if not window.timer_armed:
            self._arm_timer(addr)

    def _retransmit(self, addr, key):
        self.windows[addr].retransmitted.add(key)
        self._transmit(addr, key)

    def _arm_timer(self, addr):
        """Set the per-destination timer for the oldest in-flight fragment."""
        window = self.windows[addr]
        name = self._timer_name(addr)
        if not window.inflight:
            if window.timer_armed:
                self.cancel_timer(name)
                window.timer_armed = False
            return
        deadline = min(window.sent_at.values()) + window.current_rto()
        self.set_timer(name, max(0.0, deadline - self.now()))
        window.timer_armed = True

    def _forget(self, window, key):
        del window.inflight[key]
        window.sent_at.pop(key, None)
        window.send_seq.pop(key, None)
        window.later_acks.pop(key, None)
        window.retransmitted.discard(key)

    def _sample_rtt(self, window, rtt):
        if window.srtt is None:
            window.srtt = rtt
            window.rttvar = rtt / 2
        else:
            window.rttvar = (1 - RTO_BETA) * window.rttvar + RTO_BETA * abs(window.srtt - rtt)
            window.srtt = (1 - RTO_ALPHA) * window.srtt + RTO_ALPHA * rtt
        window.rto = min(MAX_RTO, max(MIN_RTO, window.srtt + RTO_K * window.rttvar))

    def on_datagram(self, data, addr):
        if len(data) != ACK_HEADER.size or addr not in self.windows:
            return
        kind, msg_id, frag_id = ACK_HEADER.unpack(data)
        window = self.windows[addr]
        key = (msg_id, frag_id)
        if kind != ACK_PACKET or key not in window.inflight:
            return

        # Karn's rule: an ACK for a retransmitted fragment is ambiguous.
        if key not in window.retransmitted:
            self._sample_rtt(window, self.now() - window.sent_at[key])
        window.backoff = 1
        acked_seq = window.send_seq[key]
        self._forget(window, key)
        self._on_ack(addr)

        # Fast retransmit: fragments sent before this one that are still
        # unacked have likely been lost.
        if FAST_RETX_THRESHOLD:
            for other, seq in list(window.send_seq.items()):
                if seq < acked_seq:
                    window.later_acks[other] += 1
                    if window.later_acks[other] == FAST_RETX_THRESHOLD:
                        self._on_loss(addr, timeout=False)
                        self._retransmit(addr, other)

        self._fill_window(addr)
        self._arm_timer(addr)   # follow the new oldest fragment, or cancel

    def on_timer(self, name):
        addr = self.timer_addrs.get(name)
        if addr is None:
            return
        window = self.windows[addr]
        window.timer_armed = False
        if not window.inflight:
            return
        now = self.now()
        rto = window.current_rto()
        # Small slack so float rounding doesn't skip the fragment we woke for.
        expired = [k for k, t in window.sent_at.items() if t + rto <= now + 1e-9]
        if expired:
            self._on_loss(addr, timeout=True)
            window.backoff = min(MAX_BACKOFF, window.backoff * 2)
            for key in sorted(expired, key=window.send_seq.__getitem__):
                self._retransmit(addr, key)
        self._arm_timer(addr)

    # ---- congestion-control hooks (Phase 4) ---------------------------------

    def _on_ack(self, addr):
        """A new fragment was ACKed. Phase 4: grow cwnd here."""

    def _on_loss(self, addr, timeout):
        """A fragment was judged lost (timeout=True for an RTO, False for a
        fast retransmit). Phase 4: shrink cwnd here."""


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
