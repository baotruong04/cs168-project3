import struct
from unittest.mock import Mock

import pytest
import yaml

import protocol
from protocol import INITIAL_RTO, MIN_RTO, MySender
from transportlab.api import AppMessage
from transportlab.orchestrator import run_trial


PEERS = {"receiver0": ("10.0.0.1", 5000), "receiver1": ("10.0.0.2", 5001)}


@pytest.fixture
def clocked(tmp_path):
    sim = Mock()
    clock = {"t": 0.0}
    sim.now.side_effect = lambda: clock["t"]
    endpoint = MySender("sender0", "", 0, PEERS, 0.0, 1, tmp_path, _sim=sim)
    endpoint.on_start()
    yield endpoint, sim, clock
    endpoint._finish()


def fire_pacer(endpoint, clock, addr, count=1):
    for _ in range(count):
        window = endpoint.windows[addr]
        assert window.pace_armed
        clock["t"] = window.next_send_at
        endpoint.on_timer(endpoint._pace_name(addr))


@pytest.mark.parametrize("size, lengths", [
    (0, [0]), (1459, [1459]), (1460, [1459, 1]), (2918, [1459, 1459]),
])
def test_data_fragment_format(clocked, size, lengths):
    endpoint, sim, clock = clocked
    msg = AppMessage(1234, "receiver0", size, None, 0)
    endpoint.on_app_data(msg)
    fire_pacer(endpoint, clock, PEERS["receiver0"], len(lengths) - 1)

    packets = [call.args[0] for call in sim.send.call_args_list]
    assert [len(packet) for packet in packets] == [13 + n for n in lengths]
    for frag_id, packet in enumerate(packets):
        assert struct.unpack_from("!BIII", packet) == (1, 1234, frag_id, len(lengths))
    assert b"".join(packet[13:] for packet in packets) == msg.payload


def test_individual_acks_slide_only_the_matching_window(clocked):
    endpoint, sim, clock = clocked
    sent = sim.send
    first, second = PEERS.values()
    endpoint.windows[first].cwnd = 8
    endpoint.on_app_data(AppMessage(10, "receiver0", 9 * 1459, None, 0))
    endpoint.on_app_data(AppMessage(11, "receiver0", 1, None, 0))
    endpoint.on_app_data(AppMessage(12, "receiver1", 1, None, 0))
    assert [call.args[1:] for call in sent.call_args_list] == [first, second]
    fire_pacer(endpoint, clock, first, 7)
    assert [call.args[1:] for call in sent.call_args_list[2:]] == [first] * 7
    assert not endpoint.windows[first].pace_armed  # wait for an ACK
    clock["t"] = endpoint.windows[first].next_send_at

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
    fire_pacer(endpoint, clock, first)
    assert sent.call_count == 11
    assert struct.unpack_from("!BIII", sent.call_args.args[0]) == (1, 11, 0, 1)


# ---- Phase 3: retransmission ------------------------------------------------

def ack(msg_id, frag_id):
    return struct.pack("!BII", 0, msg_id, frag_id)


def frag_of(call):
    return struct.unpack_from("!BIII", call.args[0])[1:3]


def test_timeout_retransmits_only_unacked_fragments(clocked, monkeypatch):
    monkeypatch.setattr(protocol, "FAST_RETX_THRESHOLD", 0)
    endpoint, sim, clock = clocked
    first = PEERS["receiver0"]
    endpoint.on_app_data(AppMessage(7, "receiver0", 4 * 1459, None, 0))
    name = endpoint._timer_name(first)
    sim.set_timer.assert_any_call(name, INITIAL_RTO)
    fire_pacer(endpoint, clock, first)
    missing_deadline = clock["t"] + INITIAL_RTO
    fire_pacer(endpoint, clock, first, 2)

    clock["t"] = 0.1
    for frag in (0, 2, 3):   # frag 1 is "lost"
        endpoint.on_datagram(ack(7, frag), first)
    sim.send.reset_mock()

    clock["t"] = missing_deadline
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
    fire_pacer(endpoint, clock, first, 4)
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


def test_staggered_timeouts_keep_deadlines_and_cut_window_once(clocked):
    endpoint, sim, clock = clocked
    first, second = PEERS.values()
    window = endpoint.windows[first]
    initial_cwnd = window.cwnd
    endpoint.on_app_data(AppMessage(6, "receiver0", 2 * 1459, None, 0))
    fire_pacer(endpoint, clock, first)
    second_deadline = clock["t"] + INITIAL_RTO
    sim.send.reset_mock()

    clock["t"] = INITIAL_RTO
    name = endpoint._timer_name(first)
    endpoint.on_timer(name)
    assert [frag_of(c) for c in sim.send.call_args_list] == [(6, 0)]
    assert window.timer_deadline == pytest.approx(second_deadline)
    assert window.cwnd == initial_cwnd / 2

    clock["t"] = second_deadline
    endpoint.on_timer(name)
    assert (6, 1) in window.retries
    assert window.backoff == 2 and window.cwnd == initial_cwnd / 2
    assert endpoint.windows[second].cwnd == initial_cwnd
    # A late ACK beats the paced retry. Never send the acknowledged fragment.
    endpoint.on_datagram(ack(6, 1), first)
    fire_pacer(endpoint, clock, first)
    assert sim.send.call_count == 1


@pytest.mark.parametrize("gaps", [1, 2])
def test_parity_recovers_one_gap_and_reports_multiple_gaps(tmp_path, clocked, gaps):
    sender, tx, clock = clocked
    addr = PEERS["receiver0"]
    count = protocol.STRIPE_SIZE
    # End on a short fragment, so XOR recovery must also restore its length.
    msg = AppMessage(9, "receiver0", (count - 1) * 1459 + 951, None, 0)
    sender.on_app_data(msg)
    fire_pacer(sender, clock, addr, count - 1)
    packets = [call.args[0] for call in tx.send.call_args_list]
    assert len(packets) == count + 1 and packets[-1][0] == protocol.PARITY_PACKET
    assert max(map(len, packets)) <= sender.max_datagram

    rx = Mock()
    rx.now.return_value = 0.05
    src = ("10.0.0.5", 5005)
    receiver = protocol.MyReceiver("receiver0", "", 0, {"sender0": src}, 0, 1, tmp_path,
                                   expected=[msg], _sim=rx)
    receiver.on_start()
    for packet in reversed(packets[:count - gaps]):
        receiver.on_datagram(packet, src)
    receiver.on_datagram(packets[-1], src)
    report = next(call.args[0] for call in rx.send.call_args_list
                  if call.args[0][0] == protocol.STRIPE_ACK)
    clock["t"] = 0.1
    sender.on_datagram(report, addr)
    if gaps == 1:
        assert not sender.windows[addr].inflight
        assert receiver.delivered(msg.msg_id)
    else:
        assert not receiver.delivered(msg.msg_id)
        assert set(sender.windows[addr].inflight) == {(9, count - 2), (9, count - 1)}
        fire_pacer(sender, clock, addr)
        for call in tx.send.call_args_list[len(packets):]:
            receiver.on_datagram(call.args[0], src)
    receiver.on_datagram(packets[count - 1], src)  # late original or duplicate
    rx.deliver.assert_called_once_with(msg.msg_id, msg.payload)
    receiver._finish()


def test_silent_path_sends_one_probe_until_an_ack_arrives(clocked):
    sender, sim, clock = clocked
    addr = PEERS["receiver0"]
    sender.on_app_data(AppMessage(7, "receiver0", 3 * 1459, None, 0))
    fire_pacer(sender, clock, addr, 2)
    sim.send.reset_mock()
    window = sender.windows[addr]
    for _ in range(2):
        clock["t"] = window.timer_deadline
        sender.on_timer(sender._timer_name(addr))
    assert [frag_of(call) for call in sim.send.call_args_list] == [(7, 0), (7, 0)]
    sender.on_app_data(AppMessage(8, "receiver0", 42, None, 0))
    assert sim.send.call_count == 2
    sender.on_datagram(ack(7, 0), addr)
    assert window.probe_key is None
    assert sim.send.call_count == 3


@pytest.mark.parametrize("short_rounds", [False, True], ids=["fragmented", "short-lossy-rounds"])
def test_datacenter_incast_recovers_and_meets_targets(tmp_path, short_rounds):
    pytest.importorskip("transportlab._tlsim")
    card = {
        "id": "lossy_incast", "seed": 1, "drain_s": 1,
        "flows": [{
            "pattern": "incast", "src": "sender*", "dst": "receiver*", "exclude_self": True,
            "start_s": 0.5, "period_s": 0.5, "rounds": 4,
            "burst_bytes": 84000, "msg_bytes": 7000,
        }],
        "events": [{
            "t_s": 0.85, "kind": "loss_burst", "target": "rack0-spine",
            "duration_s": 1.2, "loss_pct": 2,
        }],
    }
    if short_rounds:
        card["seed"] = 8
        card["flows"][0].update(msg_bytes=1400, burst_bytes=24 * 1400, period_s=0.7, rounds=5)
        card["events"][0].update(t_s=0.3, duration_s=3.5)
    workload = tmp_path / "incast.yaml"
    workload.write_text(yaml.safe_dump(card))
    result = run_trial("datacenter", str(workload), protocol.__file__, tmp_path / "run")
    assert result["status"] == "ok", result["events"]
    checks = result["requirements"]["checked"]
    for metric in ("reliability.min_ratio", "step_slowdown.mean_max", "overhead.max_ratio"):
        assert checks[metric]["met"], checks[metric]
