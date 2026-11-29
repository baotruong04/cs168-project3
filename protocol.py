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

from transportlab import WIRE_HEADER_BYTES
from transportlab.api import AppMessage, Receiver, Sender

SCENARIO = "datacenter"

DATA_PACKET, ACK_PACKET = 1, 0
DATA_HEADER = struct.Struct("!BIII")  # type, msg_id, zero-based frag_id, total_frags
ACK_HEADER = struct.Struct("!BII")    # type, msg_id, frag_id
PARITY_PACKET, STRIPE_ACK = 2, 3
# Last field is the XOR of payload lengths in PARITY, or a receipt bitmap in STRIPE_ACK.
# Consecutive (message, fragment) keys let both fit without changing the DATA header.
PARITY_HEADER = struct.Struct("!BBIHHH")
STRIPE_SIZE = 10


# Retransmission tuning (simulated seconds; the sim runs 100x slower than the
# real network, so base RTT is 80-100 ms here).
INITIAL_RTO = 0.125      # 25% headroom above the nominal inter-rack RTT
MIN_RTO = 0.005
MAX_RTO = 2.0
MAX_BACKOFF = 16         # cap on the exponential backoff multiplier
RTO_ALPHA, RTO_BETA, RTO_K = 1 / 8, 1 / 4, 4   # RFC 6298 constants
# Fast retransmit: resend a fragment once this many fragments sent after it
# have been ACKed. 0 disables it.
FAST_RETX_THRESHOLD = 3

# 64 full-size packets per 100 ms RTT starts each path at about 7.5 Mbps.
# Space transmissions across the RTT so concurrent senders can share queues.
INITIAL_CWND = 64
INITIAL_RTT = 0.1
ADDITIVE_INCREASE = 4.0  # packets per RTT of new ACKs
# Aggregate pacing budget across a sender's eight datacenter peers.
HOST_FLIGHT = 8 * INITIAL_CWND


@dataclass
class SendWindow:
    cwnd: float = INITIAL_CWND
    next_send_at: float = 0.0
    pace_armed: bool = False
    min_rtt: float = float("inf")
    last_ack: float = -float("inf")
    stripe: list[bytes] = field(default_factory=list)
    protected: set[tuple[int, int]] = field(default_factory=set)
    parity_credit: float = 0.0
    pending: deque[tuple[tuple[int, int], bytes]] = field(default_factory=deque)
    # Ordered set of losses waiting for a paced retransmission.
    retries: dict[tuple[int, int], None] = field(default_factory=dict)
    # Retain the exact datagram until its individual ACK so it can be retried.
    inflight: dict[tuple[int, int], bytes] = field(default_factory=dict)
    # Per in-flight fragment: when it was last (re)sent and its send-order
    # number, used for RTO deadlines and for fast retransmit.
    sent_at: dict[tuple[int, int], float] = field(default_factory=dict)
    deadlines: dict[tuple[int, int], float] = field(default_factory=dict)
    send_seq: dict[tuple[int, int], int] = field(default_factory=dict)
    later_acks: dict[tuple[int, int], int] = field(default_factory=dict)
    retransmitted: set[tuple[int, int]] = field(default_factory=set)
    next_seq: int = 0
    # Sequence boundary of the flight for which we last reduced cwnd.
    recovery_until: int = -1
    # RTT estimate (RFC 6298) and timeout state.
    srtt: float | None = None
    rttvar: float = 0.0
    rto: float = INITIAL_RTO
    backoff: int = 1
    backoff_until: int = -1
    probe_key: tuple[int, int] | None = None
    timer_deadline: float | None = None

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
        self.pace_addrs = {self._pace_name(addr): addr for addr in self.windows}

    @staticmethod
    def _timer_name(addr):
        return f"rto:{addr[0]}:{addr[1]}"

    @staticmethod
    def _pace_name(addr):
        return f"pace:{addr[0]}:{addr[1]}"

    def _active_paths(self, now, rtt):
        return sum(bool(w.pending or w.inflight) or now - w.last_ack < rtt
                   for w in self.windows.values())

    def on_app_data(self, msg: AppMessage):
        addr = self.peer(msg.dst)
        window = self.windows[addr]
        # After a quiet RTT the previous round's congestion estimate is stale.
        # Retain learned capacity for sparse transfers, bounded by the host budget.
        if not window.inflight and window.srtt and self.now() - window.last_ack > window.srtt:
            window.cwnd = min(HOST_FLIGHT, max(window.cwnd, INITIAL_CWND / 2))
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
        now = self.now()
        if window.probe_key is not None:
            return
        while window.retries or (window.pending and len(window.inflight) < int(window.cwnd)):
            if window.next_send_at > now + 1e-9:
                if not window.pace_armed:
                    self.set_timer(self._pace_name(addr), window.next_send_at - now)
                    window.pace_armed = True
                return
            if window.retries:
                key = next(iter(window.retries))
                del window.retries[key]
                window.retransmitted.add(key)
            else:
                key, packet = window.pending.popleft()
                window.inflight[key] = packet
            self._transmit(addr, key)
            packet = window.inflight[key]
            extra_bytes = 0 if key in window.retransmitted else self._protect(addr, packet)
            wire_mtu = self.max_datagram + WIRE_HEADER_BYTES
            packets = max(0.25, (len(packet) + WIRE_HEADER_BYTES + extra_bytes) / wire_mtu)
            rtt = window.srtt or INITIAL_RTT
            base_rtt = window.min_rtt if window.srtt else INITIAL_RTT
            host_interval = base_rtt * self._active_paths(now, rtt) / HOST_FLIGHT
            window.next_send_at = now + packets * max(rtt / window.cwnd, host_interval)

    def _protect(self, addr, packet):
        """Group consecutive originals and return the parity wire bytes to pace."""
        window = self.windows[addr]
        size = len(packet) - DATA_HEADER.size
        # Reserve the cost of DATA and its ACK before budgeting optional parity.
        wire_cost = len(packet) + ACK_HEADER.size + 2 * WIRE_HEADER_BYTES
        window.parity_credit = min(2 * self.max_datagram,
                                   window.parity_credit + 1.19 * size - wire_cost)
        _, msg, frag, total = DATA_HEADER.unpack_from(packet)
        stripe = window.stripe
        if total > 65535:
            stripe.clear()
            return 0
        if stripe:
            _, prev_msg, prev_frag, prev_total = DATA_HEADER.unpack_from(stripe[-1])
            step, next_frag = divmod(prev_frag + 1, prev_total)
            if total != prev_total or (msg, frag) != (prev_msg + step, next_frag):
                stripe.clear()
        stripe.append(packet)
        remaining = len(window.pending)
        # Split a short final flight into two comparable groups rather than
        # leaving its last one or two packets waiting for the retransmit timer.
        if STRIPE_SIZE < len(stripe) + remaining < 2 * STRIPE_SIZE:
            target = (len(stripe) + remaining + 1) // 2
        else:
            target = STRIPE_SIZE
        if len(stripe) < target and (remaining or len(stripe) < 4):
            return 0

        width = max(len(item) for item in stripe) - DATA_HEADER.size
        parity_bytes = PARITY_HEADER.size + width + WIRE_HEADER_BYTES
        cost = parity_bytes + PARITY_HEADER.size + WIRE_HEADER_BYTES
        if window.parity_credit < cost:
            stripe.clear()
            return 0

        _, first_msg, first_frag, _ = DATA_HEADER.unpack_from(stripe[0])
        parity = length_xor = 0
        for item in stripe:
            body = item[DATA_HEADER.size:]
            parity ^= int.from_bytes(body, "little")
            length_xor ^= len(body)
            _, member, index, _ = DATA_HEADER.unpack_from(item)
            if (member, index) in window.inflight:
                window.protected.add((member, index))
        header = PARITY_HEADER.pack(PARITY_PACKET, len(stripe), first_msg,
                                    first_frag, total, length_xor)
        self.send_datagram(header + parity.to_bytes(width, "little"), to=addr)
        window.parity_credit -= cost
        stripe.clear()
        return parity_bytes

    def _transmit(self, addr, key):
        """(Re)send one in-flight fragment and stamp it for RTO / fast retx."""
        window = self.windows[addr]
        window.sent_at[key] = self.now()
        delay = window.current_rto()
        if window.probe_key == key:
            delay = 1.5 * (window.srtt or INITIAL_RTT)
        window.deadlines[key] = window.sent_at[key] + delay
        window.send_seq[key] = window.next_seq
        window.next_seq += 1
        window.later_acks[key] = 0
        self.send_datagram(window.inflight[key], to=addr)
        if key in window.retransmitted:
            window.parity_credit -= len(window.inflight[key]) + ACK_HEADER.size + 2 * WIRE_HEADER_BYTES
        if window.timer_deadline is None or window.deadlines[key] < window.timer_deadline:
            self._arm_timer(addr)

    @staticmethod
    def _queue_retry(window, key):
        window.retries[key] = None
        del window.deadlines[key]

    def _arm_timer(self, addr):
        """Wake at the earliest outstanding deadline, including after backoff."""
        window = self.windows[addr]
        name = self._timer_name(addr)
        if not window.deadlines:
            if window.timer_deadline is not None:
                self.cancel_timer(name)
                window.timer_deadline = None
            return
        deadline = (window.deadlines[window.probe_key] if window.probe_key is not None
                    else min(window.deadlines.values()))
        if deadline != window.timer_deadline:
            self.set_timer(name, max(0.0, deadline - self.now()))
            window.timer_deadline = deadline

    def _forget(self, window, key):
        del window.inflight[key]
        window.sent_at.pop(key, None)
        window.deadlines.pop(key, None)
        window.retries.pop(key, None)
        window.send_seq.pop(key, None)
        window.later_acks.pop(key, None)
        window.retransmitted.discard(key)
        window.protected.discard(key)

    def _sample_rtt(self, window, rtt):
        window.min_rtt = min(window.min_rtt, rtt)
        if window.srtt is None:
            window.srtt = rtt
            window.rttvar = rtt / 2
        else:
            window.rttvar = (1 - RTO_BETA) * window.rttvar + RTO_BETA * abs(window.srtt - rtt)
            window.srtt = (1 - RTO_ALPHA) * window.srtt + RTO_ALPHA * rtt
        margin = max(0.2 * window.srtt, RTO_K * window.rttvar)
        window.rto = min(MAX_RTO, max(MIN_RTO, window.srtt + margin))

    def on_datagram(self, data, addr):
        if addr not in self.windows:
            return
        if len(data) == PARITY_HEADER.size and data[0] == STRIPE_ACK:
            self._on_stripe_ack(addr, data)
            return
        if len(data) != ACK_HEADER.size:
            return
        kind, msg_id, frag_id = ACK_HEADER.unpack(data)
        window = self.windows[addr]
        key = (msg_id, frag_id)
        if kind != ACK_PACKET or key not in window.inflight:
            return

        # Karn's rule: an ACK for a retransmitted fragment is ambiguous.
        first_transmission = key not in window.retransmitted
        if first_transmission:
            self._sample_rtt(window, self.now() - window.sent_at[key])
        window.probe_key = None
        window.last_ack = self.now()
        window.backoff = 1
        acked_seq = window.send_seq[key]
        self._forget(window, key)
        if acked_seq > window.recovery_until:
            increase = ADDITIVE_INCREASE / window.cwnd
            if (first_transmission and len(window.pending) >= INITIAL_CWND
                    and window.srtt <= 1.05 * window.min_rtt
                    and self._active_paths(window.last_ack, window.srtt) <= 2):
                increase = 1.0
            window.cwnd += increase

        # Fast retransmit: fragments sent before this one that are still
        # unacked have likely been lost.
        if FAST_RETX_THRESHOLD and first_transmission:
            for other, seq in list(window.send_seq.items()):
                if seq < acked_seq and other not in window.retries and other not in window.protected:
                    window.later_acks[other] += 1
                    if window.later_acks[other] == FAST_RETX_THRESHOLD:
                        self._on_loss(window, seq, timeout=False)
                        self._queue_retry(window, other)

        self._fill_window(addr)
        self._arm_timer(addr)   # follow the new oldest fragment, or cancel

    def _on_stripe_ack(self, addr, data):
        _, count, first_msg, first_frag, total, received = PARITY_HEADER.unpack(data)
        if not (2 <= count <= STRIPE_SIZE and first_frag < total):
            return
        window = self.windows[addr]
        for bit in range(count):
            offset, frag = divmod(first_frag + bit, total)
            key = first_msg + offset, frag
            if key not in window.protected:
                continue
            window.probe_key = None
            window.last_ack = self.now()
            window.backoff = 1
            if received & (1 << bit):
                self._forget(window, key)
            elif key not in window.retries and key not in window.retransmitted:
                self._on_loss(window, window.send_seq[key], timeout=False)
                self._queue_retry(window, key)
        self._fill_window(addr)
        self._arm_timer(addr)

    def on_timer(self, name):
        if name in self.pace_addrs:
            addr = self.pace_addrs[name]
            self.windows[addr].pace_armed = False
            self._fill_window(addr)
            return
        addr = self.timer_addrs.get(name)
        if addr is None:
            return
        window = self.windows[addr]
        window.timer_deadline = None
        if not window.inflight:
            return
        now = self.now()
        # Small slack so float rounding doesn't skip the fragment we woke for.
        expired = [k for k, deadline in window.deadlines.items() if deadline <= now + 1e-9]
        # With a whole flight outstanding and no ACK progress, probe using
        # one real fragment until the path responds. Other paths keep sending.
        silent = now - window.last_ack > 1.1 * (window.srtt or INITIAL_RTT)
        if expired and len(window.inflight) > 2 and silent:
            if window.probe_key is None:
                window.probe_key = min(expired, key=window.send_seq.__getitem__)
                self._on_loss(window, window.send_seq[window.probe_key], timeout=True)
            key = window.probe_key
            window.retransmitted.add(key)
            self._transmit(addr, key)
        elif expired:
            newest = max(window.send_seq[k] for k in expired)
            self._on_loss(window, newest, timeout=True)
            if newest > window.backoff_until:
                window.backoff = min(MAX_BACKOFF, window.backoff * 2)
                window.backoff_until = window.next_seq - 1
            for key in sorted(expired, key=window.send_seq.__getitem__):
                self._queue_retry(window, key)
            self._fill_window(addr)
        self._arm_timer(addr)

    @staticmethod
    def _on_loss(window, seq, timeout):
        # Several gaps in one flight can trigger fast retransmit and timeout.
        # Cut once for that flight, while still repairing each missing packet.
        if seq > window.recovery_until:
            window.cwnd = max(2.0, window.cwnd * (0.5 if timeout else 0.9))
            window.recovery_until = window.next_seq - 1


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
        self.recent = {}

    def _recover(self, data, addr):
        # Parity is best effort. Two gaps, late parity, or an evicted member
        # are all handled by the sender's normal retransmission path.
        if len(data) < PARITY_HEADER.size:
            return
        _, count, first_msg, first_frag, total, size = PARITY_HEADER.unpack_from(data)
        if not (2 <= count <= STRIPE_SIZE and first_frag < total):
            return
        if first_msg + (first_frag + count - 1) // total > 0xffffffff:
            return
        body = data[PARITY_HEADER.size:]
        parity = int.from_bytes(body, "little")
        received = 0
        recent = self.recent.get(addr, {})
        for bit in range(count):
            offset, frag = divmod(first_frag + bit, total)
            key = first_msg + offset, frag
            packet = recent.get(key)
            if packet is None:
                missing = key
            else:
                parity ^= int.from_bytes(packet, "little")
                size ^= len(packet)
                received |= 1 << bit
        recovered = None
        if (received.bit_count() == count - 1 and size <= len(body)
                and parity.bit_length() <= 8 * size):
            msg, frag = missing
            header = DATA_HEADER.pack(DATA_PACKET, msg, frag, total)
            recovered = header + parity.to_bytes(size, "little")
            received = (1 << count) - 1
        report = PARITY_HEADER.pack(STRIPE_ACK, count, first_msg, first_frag, total, received)
        self.send_datagram(report, to=addr)
        return recovered

    def on_datagram(self, data, addr):
        """A datagram arrived from the network. You'll need this.

        Call self.deliver(msg_id, payload) when you have a whole message.
        `addr` is where it came from, if you want to reply.
        """

        if not isinstance(data, bytes) or not data:
            return
        if data[0] == PARITY_PACKET:
            data = self._recover(data, addr)
        if not data or len(data) < DATA_HEADER.size or data[0] != DATA_PACKET:
            return

        p_type, msg_id, frag_id, total_frag, payload = parse_packet(data)
        recent = self.recent.setdefault(addr, {})
        recent[msg_id, frag_id] = payload
        if len(recent) > 4 * STRIPE_SIZE:
            del recent[next(iter(recent))]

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
