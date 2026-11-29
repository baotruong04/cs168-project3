import struct
from unittest.mock import Mock

import pytest

from protocol import MySender
from transportlab.api import AppMessage


PEERS = {"receiver0": ("10.0.0.1", 5000), "receiver1": ("10.0.0.2", 5001)}


@pytest.fixture
def sender(tmp_path):
    sim = Mock()
    sim.now.return_value = 0.0
    endpoint = MySender("sender0", "", 0, PEERS, 0.0, 1, tmp_path, _sim=sim)
    endpoint.on_start()
    yield endpoint, sim.send
    endpoint._finish()


@pytest.mark.parametrize("size, lengths", [
    (0, [0]), (1459, [1459]), (1460, [1459, 1]), (2918, [1459, 1459]),
])
def test_data_fragment_format(sender, size, lengths):
    endpoint, sent = sender
    msg = AppMessage(1234, "receiver0", size, None, 0)
    endpoint.on_app_data(msg)

    packets = [call.args[0] for call in sent.call_args_list]
    assert [len(packet) for packet in packets] == [13 + n for n in lengths]
    for frag_id, packet in enumerate(packets):
        assert struct.unpack_from("!BIII", packet) == (1, 1234, frag_id, len(lengths))
    assert b"".join(packet[13:] for packet in packets) == msg.payload


def test_individual_acks_slide_only_the_matching_window(sender):
    endpoint, sent = sender
    first, second = PEERS.values()
    endpoint.on_app_data(AppMessage(10, "receiver0", 9 * 1459, None, 0))
    endpoint.on_app_data(AppMessage(11, "receiver0", 1, None, 0))
    endpoint.on_app_data(AppMessage(12, "receiver1", 1, None, 0))
    assert [call.args[1:] for call in sent.call_args_list] == [first] * 8 + [second]

    ack = struct.pack("!BII", 0, 10, 5)
    endpoint.on_datagram(ack, second)
    endpoint.on_datagram(ack[:-1], first)
    endpoint.on_datagram(struct.pack("!BII", 1, 10, 5), first)
    endpoint.on_datagram(struct.pack("!BII", 0, 10, 8), first)  # still queued
    assert sent.call_count == 9

    endpoint.on_datagram(ack, first)
    endpoint.on_datagram(ack, first)  # duplicate
    assert sent.call_count == 10
    assert struct.unpack_from("!BIII", sent.call_args.args[0]) == (1, 10, 8, 9)

    endpoint.on_datagram(struct.pack("!BII", 0, 10, 0), first)
    assert sent.call_count == 11
    assert struct.unpack_from("!BIII", sent.call_args.args[0]) == (1, 11, 0, 1)


# ---- Phase 3: retransmission ------------------------------------------------

import protocol
from protocol import INITIAL_RTO, MIN_RTO


def ack(msg_id, frag_id):
    return struct.pack("!BII", 0, msg_id, frag_id)


def frag_of(call):
    return struct.unpack_from("!BIII", call.args[0])[1:3]


@pytest.fixture
def clocked(tmp_path):
    sim = Mock()
    clock = {"t": 0.0}
    sim.now.side_effect = lambda: clock["t"]
    endpoint = MySender("sender0", "", 0, PEERS, 0.0, 1, tmp_path, _sim=sim)
    endpoint.on_start()
    yield endpoint, sim, clock
    endpoint._finish()


def test_timeout_retransmits_only_unacked_fragments(clocked, monkeypatch):
    monkeypatch.setattr(protocol, "FAST_RETX_THRESHOLD", 0)
    endpoint, sim, clock = clocked
    first = PEERS["receiver0"]
    endpoint.on_app_data(AppMessage(7, "receiver0", 4 * 1459, None, 0))
    name = endpoint._timer_name(first)
    assert sim.set_timer.call_args.args == (name, INITIAL_RTO)

    clock["t"] = 0.1
    for frag in (0, 2, 3):   # frag 1 is "lost"
        endpoint.on_datagram(ack(7, frag), first)
    sim.send.reset_mock()

    clock["t"] = INITIAL_RTO
    endpoint.on_timer(name)
    assert [frag_of(c) for c in sim.send.call_args_list] == [(7, 1)]

    endpoint.on_datagram(ack(7, 1), first)
    assert sim.cancel_timer.call_args.args == (name,)
    assert not endpoint.windows[first].inflight


def test_timeout_backs_off_and_ack_resets(clocked, monkeypatch):
    monkeypatch.setattr(protocol, "FAST_RETX_THRESHOLD", 0)
    endpoint, sim, clock = clocked
    first = PEERS["receiver0"]
    name = endpoint._timer_name(first)
    window = endpoint.windows[first]
    endpoint.on_app_data(AppMessage(1, "receiver0", 10, None, 0))

    clock["t"] = INITIAL_RTO
    endpoint.on_timer(name)
    assert window.backoff == 2
    assert sim.set_timer.call_args.args == (name, pytest.approx(2 * INITIAL_RTO))

    # A spurious early wakeup resends nothing.
    sim.send.reset_mock()
    clock["t"] = INITIAL_RTO + 0.1
    endpoint.on_timer(name)
    assert sim.send.call_count == 0

    clock["t"] = 3 * INITIAL_RTO
    endpoint.on_timer(name)
    assert sim.send.call_count == 1 and window.backoff == 4

    # Karn: the ACK of a retransmission gives no RTT sample, but resets backoff.
    endpoint.on_datagram(ack(1, 0), first)
    assert window.srtt is None and window.backoff == 1


def test_rtt_estimate_sets_rto(clocked):
    endpoint, sim, clock = clocked
    first = PEERS["receiver0"]
    window = endpoint.windows[first]
    endpoint.on_app_data(AppMessage(1, "receiver0", 10, None, 0))
    clock["t"] = 0.1
    endpoint.on_datagram(ack(1, 0), first)
    assert window.srtt == pytest.approx(0.1)
    assert window.rto == pytest.approx(max(MIN_RTO, 0.1 + 4 * 0.05))


def test_fast_retransmit_after_three_later_acks(clocked):
    endpoint, sim, clock = clocked
    first = PEERS["receiver0"]
    endpoint.on_app_data(AppMessage(3, "receiver0", 5 * 1459, None, 0))
    sim.send.reset_mock()
    clock["t"] = 0.1
    endpoint.on_datagram(ack(3, 1), first)
    endpoint.on_datagram(ack(3, 2), first)
    assert sim.send.call_count == 0
    endpoint.on_datagram(ack(3, 3), first)
    assert [frag_of(c) for c in sim.send.call_args_list] == [(3, 0)]
    endpoint.on_datagram(ack(3, 4), first)   # no second fast retransmit
    assert sim.send.call_count == 1
    assert (3, 0) in endpoint.windows[first].retransmitted


def test_ack_loss_duplicate_ack_is_harmless(clocked):
    endpoint, sim, clock = clocked
    first = PEERS["receiver0"]
    endpoint.on_app_data(AppMessage(5, "receiver0", 10, None, 0))
    clock["t"] = INITIAL_RTO
    endpoint.on_timer(endpoint._timer_name(first))   # ACK was lost; resend
    endpoint.on_datagram(ack(5, 0), first)
    endpoint.on_datagram(ack(5, 0), first)           # ACK for the duplicate
    assert not endpoint.windows[first].inflight
    assert sim.send.call_count == 2
