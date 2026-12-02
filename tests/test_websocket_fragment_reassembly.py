"""Regression tests for WebSocket message reassembly and size accounting.

These tests exercise the reader the way the wire does: fragmented data
frames may be interleaved with control frames (PING/PONG/CLOSE) and with
permessage-deflate compression.  They pin the invariants from the
WebSocket framing rules:

* fragments of one message are reassembled into a single message;
* the cumulative reassembled size is capped at ``max_msg_size`` and a
  message of exactly the limit is accepted;
* interleaved control frames are delivered independently and never corrupt
  the reassembly or the UTF-8 validation of a TEXT message;
* permessage-deflate, BINARY payloads and CLOSE codes keep working;
* once the reader is in a terminal failure state no further data is read.
"""

import asyncio
import struct
import zlib
from unittest import mock

import pytest

from aiohttp._websocket.helpers import (
    PACK_CLOSE_CODE,
    PACK_LEN1,
    PACK_LEN2,
    PACK_LEN3,
    websocket_mask,
)
from aiohttp._websocket.models import WS_DEFLATE_TRAILING
from aiohttp._websocket.reader import WebSocketDataQueue, WebSocketReader
from aiohttp.http import WSCloseCode, WSMsgType


def compress_payload(payload: bytes) -> bytes:
    compressor = zlib.compressobj(level=9, wbits=-9)
    compressed = compressor.compress(payload) + compressor.flush(zlib.Z_SYNC_FLUSH)
    # The writer strips the sync-flush trailer; the reader re-adds it.
    assert compressed.endswith(WS_DEFLATE_TRAILING)
    return compressed[: -len(WS_DEFLATE_TRAILING)]


def build_frame(
    payload: bytes,
    opcode: int,
    *,
    fin: bool = True,
    compress: bool = False,
    rsv1: bool | None = None,
    mask: bool = False,
) -> bytes:
    """Build one WebSocket frame.

    ``compress`` compresses ``payload`` as a whole permessage-deflate
    message.  ``rsv1`` forces the RSV1 bit independently, which is how the
    first fragment of a compressed *fragmented* message is marked while the
    compressed bytes themselves are split across frames.
    """
    if compress:
        payload = compress_payload(payload)
    if rsv1 is None:
        rsv1 = compress

    first_byte = (0x80 if fin else 0) | (opcode & 0x0F)
    if rsv1:
        first_byte |= 0x40  # RSV1

    mask_bit = 0x80 if mask else 0
    length = len(payload)
    if length < 126:
        header = PACK_LEN1(first_byte, length | mask_bit)
    elif length < 65536:
        header = PACK_LEN2(first_byte, 126 | mask_bit, length)
    else:
        header = PACK_LEN3(first_byte, 127 | mask_bit, length)

    if mask:
        mask_bytes = struct.pack("!I", 0x01020304)
        masked = bytearray(payload)
        websocket_mask(mask_bytes, masked)
        return header + mask_bytes + bytes(masked)
    return header + payload


def build_close_frame(code: int = WSCloseCode.OK, reason: bytes = b"") -> bytes:
    return build_frame(PACK_CLOSE_CODE(code) + reason, WSMsgType.CLOSE)


def make_queue(
    loop: asyncio.AbstractEventLoop, limit: int = 2**16
) -> WebSocketDataQueue:
    return WebSocketDataQueue(mock.Mock(_reading_paused=False), limit, loop=loop)


def make_reader(
    queue: WebSocketDataQueue,
    max_msg_size: int = 4 * 1024 * 1024,
    *,
    compress: bool = True,
    decode_text: bool = True,
) -> WebSocketReader:
    return WebSocketReader(
        queue, max_msg_size, compress=compress, decode_text=decode_text
    )


def messages(queue: WebSocketDataQueue) -> list:
    return list(queue._buffer)


def error_code(queue: WebSocketDataQueue) -> int | None:
    # Use the public accessor: the Cython queue keeps _exception as a
    # C-private attribute that is not visible from Python.
    exc = queue.exception()
    return getattr(exc, "code", None) if exc is not None else None


def feed_all(reader: WebSocketReader, chunks: list[bytes]) -> None:
    for chunk in chunks:
        reader.feed_data(chunk)


# ---------------------------------------------------------------------------
# Maximum message size: the limit is inclusive (exactly max_msg_size is ok).
# ---------------------------------------------------------------------------


def test_text_of_exact_max_size_is_accepted(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 256, compress=False)

    reader.feed_data(build_frame(b"a" * 256, WSMsgType.TEXT))

    assert queue.exception() is None
    msg = messages(queue)[0]
    assert msg.type is WSMsgType.TEXT
    assert msg.data == "a" * 256
    assert msg.size == 256


def test_binary_of_exact_max_size_is_accepted(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 256, compress=False)

    reader.feed_data(build_frame(b"\x00" * 256, WSMsgType.BINARY))

    assert queue.exception() is None
    msg = messages(queue)[0]
    assert msg.type is WSMsgType.BINARY
    assert msg.data == b"\x00" * 256


@pytest.mark.parametrize("opcode", (WSMsgType.TEXT, WSMsgType.BINARY))
def test_message_one_byte_over_max_size_is_rejected(
    event_loop: asyncio.AbstractEventLoop, opcode: int
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 256, compress=False)

    reader.feed_data(build_frame(b"a" * 257, opcode))

    assert error_code(queue) == WSCloseCode.MESSAGE_TOO_BIG


def test_fragments_accumulating_to_exact_max_size_are_accepted(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 256, compress=False)

    feed_all(
        reader,
        [
            build_frame(b"a" * 100, WSMsgType.TEXT, fin=False),
            build_frame(b"b" * 156, WSMsgType.CONTINUATION, fin=True),
        ],
    )

    assert queue.exception() is None
    msg = messages(queue)[0]
    assert msg.type is WSMsgType.TEXT
    assert msg.data == "a" * 100 + "b" * 156


def test_fragments_accumulating_over_max_size_are_rejected(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 256, compress=False)

    feed_all(
        reader,
        [
            build_frame(b"a" * 100, WSMsgType.TEXT, fin=False),
            build_frame(b"b" * 157, WSMsgType.CONTINUATION, fin=True),
        ],
    )

    assert error_code(queue) == WSCloseCode.MESSAGE_TOO_BIG
    assert not messages(queue)


def test_many_tiny_fragments_cumulative_size_is_capped(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 256, compress=False)

    fragments = [
        build_frame(
            b"a",
            WSMsgType.TEXT if index == 0 else WSMsgType.CONTINUATION,
            fin=index == 299,
        )
        for index in range(300)
    ]
    feed_all(reader, fragments)

    assert error_code(queue) == WSCloseCode.MESSAGE_TOO_BIG


def test_set_max_msg_size_accepts_in_flight_frame_of_exact_size(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 4 * 1024 * 1024, compress=False)
    frame = build_frame(b"a" * 256, WSMsgType.TEXT)

    # First half of the frame is already buffered under the old, larger limit.
    assert reader.feed_data(frame[:100]) == (False, b"")
    reader.set_max_msg_size(256)
    assert queue.exception() is None

    reader.feed_data(frame[100:])

    assert queue.exception() is None
    msg = messages(queue)[0]
    assert msg.data == "a" * 256


def test_set_max_msg_size_rejects_in_flight_frame_over_new_limit(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 4 * 1024 * 1024, compress=False)
    frame = build_frame(b"a" * 257, WSMsgType.TEXT)

    reader.feed_data(frame[:100])
    reader.set_max_msg_size(256)

    assert error_code(queue) == WSCloseCode.MESSAGE_TOO_BIG


# ---------------------------------------------------------------------------
# Control frames interleaved inside a fragmented message.
# ---------------------------------------------------------------------------


def test_fragmented_text_with_interleaved_ping_and_pong(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    stream = b"".join(
        [
            build_frame("hel".encode(), WSMsgType.TEXT, fin=False),
            build_frame(b"ping-payload", WSMsgType.PING),
            build_frame("lo".encode(), WSMsgType.CONTINUATION, fin=True),
            build_frame(b"pong-payload", WSMsgType.PONG),
        ]
    )
    reader.feed_data(stream)

    assert queue.exception() is None
    assert [msg.type for msg in messages(queue)] == [
        WSMsgType.PING,
        WSMsgType.TEXT,
        WSMsgType.PONG,
    ]
    assert messages(queue)[0].data == b"ping-payload"
    assert messages(queue)[1].data == "hello"
    assert messages(queue)[2].data == b"pong-payload"


def test_interleaved_controls_across_split_feeds_and_bytes(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    stream = b"".join(
        [
            build_frame(b"abc", WSMsgType.TEXT, fin=False),
            build_frame(b"p", WSMsgType.PING, mask=True),
            build_frame(b"def", WSMsgType.CONTINUATION, fin=True),
        ]
    )
    # Feed the whole stream one byte at a time to exercise the tail buffer.
    for byte in stream:
        reader.feed_data(bytes([byte]))

    assert queue.exception() is None
    assert [msg.type for msg in messages(queue)] == [WSMsgType.PING, WSMsgType.TEXT]
    assert messages(queue)[0].data == b"p"
    assert messages(queue)[1].data == "abcdef"


def test_interleaved_control_does_not_break_split_utf8_validation(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    # "é" is U+00E9 encoded as the two bytes 0xC3 0xA9; split the sequence
    # across the fragment boundary and put a PING in between.
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    feed_all(
        reader,
        [
            build_frame(b"x\xc3", WSMsgType.TEXT, fin=False),
            build_frame(b"ctrl", WSMsgType.PING),
            build_frame(b"\xa9y", WSMsgType.CONTINUATION, fin=True),
        ],
    )

    assert queue.exception() is None
    assert [msg.type for msg in messages(queue)] == [WSMsgType.PING, WSMsgType.TEXT]
    assert messages(queue)[1].data == "xéy"


def test_invalid_utf8_split_across_fragments_is_rejected(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    feed_all(
        reader,
        [
            build_frame(b"x\xff", WSMsgType.TEXT, fin=False),
            build_frame(b"y", WSMsgType.CONTINUATION, fin=True),
        ],
    )

    assert error_code(queue) == WSCloseCode.INVALID_TEXT
    assert not messages(queue)


def test_masked_fragmented_binary_with_interleaved_ping(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    payload = bytes(range(256)) * 4
    split = len(payload) // 2
    queue = make_queue(event_loop)
    reader = make_reader(queue, 4096, compress=False)

    feed_all(
        reader,
        [
            build_frame(payload[:split], WSMsgType.BINARY, fin=False, mask=True),
            build_frame(b"x", WSMsgType.PING, mask=True),
            build_frame(payload[split:], WSMsgType.CONTINUATION, fin=True, mask=True),
        ],
    )

    assert queue.exception() is None
    assert [msg.type for msg in messages(queue)] == [WSMsgType.PING, WSMsgType.BINARY]
    assert messages(queue)[0].data == b"x"
    assert messages(queue)[1].data == payload


def test_close_interleaved_inside_fragment_stream_preserves_message(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    # RFC 6455 allows control frames (including CLOSE) to be interleaved in
    # a fragmented message.  The CLOSE is delivered first, but the in-flight
    # message still reassembles correctly.
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    reader.feed_data(
        b"".join(
            [
                build_frame(b"part1", WSMsgType.TEXT, fin=False),
                build_close_frame(WSCloseCode.OK),
                build_frame(b"part2", WSMsgType.CONTINUATION, fin=True),
            ]
        )
    )

    assert queue.exception() is None
    assert [msg.type for msg in messages(queue)] == [WSMsgType.CLOSE, WSMsgType.TEXT]
    close_msg, text_msg = messages(queue)
    assert close_msg.data == WSCloseCode.OK
    assert close_msg.extra == ""
    assert text_msg.data == "part1part2"


# ---------------------------------------------------------------------------
# permessage-deflate combined with fragmentation and interleaved controls.
# ---------------------------------------------------------------------------


def test_compressed_fragmented_message_with_interleaved_ping(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    text = ("Hello WebSocket permessage-deflate! " * 20).encode()
    compressed_payload = compress_payload(text)
    mid = len(compressed_payload) // 2

    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024 * 1024, compress=True)

    feed_all(
        reader,
        [
            # The compressed stream is split across fragments; only the first
            # data frame carries RSV1, and the slices are sent as-is.
            build_frame(compressed_payload[:mid], WSMsgType.TEXT, fin=False, rsv1=True),
            build_frame(b"ctrl", WSMsgType.PING),
            build_frame(compressed_payload[mid:], WSMsgType.CONTINUATION, fin=True),
        ],
    )

    assert queue.exception() is None
    assert [msg.type for msg in messages(queue)] == [WSMsgType.PING, WSMsgType.TEXT]
    assert messages(queue)[1].data == text.decode()


def test_compressed_message_at_exact_max_size_accepted(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 256, compress=True)

    reader.feed_data(build_frame(b"z" * 256, WSMsgType.TEXT, compress=True))

    assert queue.exception() is None
    assert messages(queue)[0].data == "z" * 256


def test_compressed_message_over_max_size_rejected(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 256, compress=True)

    reader.feed_data(build_frame(b"z" * 257, WSMsgType.TEXT, compress=True))

    assert error_code(queue) == WSCloseCode.MESSAGE_TOO_BIG


# ---------------------------------------------------------------------------
# Close code compatibility.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (WSCloseCode.OK, b""),
        (WSCloseCode.GOING_AWAY, b"bye"),
        (1000, b""),
        (3000, b"policy"),
        (4999, b"max"),
    ],
)
def test_valid_close_codes_preserved(
    event_loop: asyncio.AbstractEventLoop, code: int, reason: bytes
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    reader.feed_data(build_close_frame(code, reason))

    assert queue.exception() is None
    msg = messages(queue)[0]
    assert msg.type is WSMsgType.CLOSE
    assert msg.data == code
    assert msg.extra == reason.decode("utf-8")


@pytest.mark.parametrize("code", (1004, 1005, 1006, 1015, 5000))
def test_invalid_close_codes_rejected(
    event_loop: asyncio.AbstractEventLoop, code: int
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    reader.feed_data(build_close_frame(code))

    assert error_code(queue) == WSCloseCode.PROTOCOL_ERROR


def test_invalid_utf8_close_reason_rejected(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    reader.feed_data(build_close_frame(WSCloseCode.OK, b"\xf4\x90\x80\x80"))

    assert error_code(queue) == WSCloseCode.INVALID_TEXT


# ---------------------------------------------------------------------------
# Terminal state: after a parser failure the reader stops consuming data.
# ---------------------------------------------------------------------------


def test_reader_remembers_terminal_error(event_loop: asyncio.AbstractEventLoop) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    # Orphan continuation is a protocol error.
    error, _ = reader.feed_data(build_frame(b"x", WSMsgType.CONTINUATION))
    assert error is True
    assert error_code(queue) == WSCloseCode.PROTOCOL_ERROR
    first_exc = queue.exception()

    # Once terminal, further feeds are not parsed: the API signals the error
    # and the recorded failure (and empty queue) stays unchanged, so a later
    # frame can never be delivered as a half or full message.
    later_frame = build_frame(b"later", WSMsgType.TEXT)
    error, _data = reader.feed_data(later_frame)
    assert error is True
    assert queue.exception() is first_exc
    assert error_code(queue) == WSCloseCode.PROTOCOL_ERROR
    assert not messages(queue)


async def test_queue_read_delivers_reassembled_message(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    reader.feed_data(
        build_frame(b"line1", WSMsgType.TEXT, fin=False)
        + build_frame(b"", WSMsgType.PING)
        + build_frame(b"line2", WSMsgType.CONTINUATION, fin=True)
    )

    ping = await queue.read()
    assert ping.type is WSMsgType.PING
    text = await queue.read()
    assert text.type is WSMsgType.TEXT
    assert text.data == "line1line2"


async def test_queue_read_raises_recorded_error_after_terminal_close(
    event_loop: asyncio.AbstractEventLoop,
) -> None:
    queue = make_queue(event_loop)
    reader = make_reader(queue, 1024, compress=False)

    reader.feed_data(build_close_frame(1006))
    exc = queue.exception()
    assert isinstance(exc, Exception)

    with pytest.raises(Exception) as ctx:
        await queue.read()
    assert ctx.value is exc
