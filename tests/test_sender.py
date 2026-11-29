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
