"""Regression tests for per-checkout ownership tickets in ``BaseConnector``.

The ticket guarantees that cancellation, timeout and DNS/connect failures
reconcile the checkout's quota slot and wake queued waiters, and that a
protocol obtained by a failed checkout is closed instead of being leaked or
handed to a later request with the previous request's protocol state.
"""

import asyncio
import contextlib
import gc
import socket
from collections import deque
from typing import Any
from unittest import mock

import pytest
from yarl import URL

import aiohttp
from aiohttp import ClientTimeout, web
from aiohttp.client_exceptions import ClientConnectorDNSError
from aiohttp.client_proto import ResponseHandler
from aiohttp.connector import BaseConnector
from aiohttp.tracing import Trace


def _mock_proto(
    loop: asyncio.AbstractEventLoop, *, should_close: bool = False
) -> mock.Mock:
    closed: asyncio.Future[None] = loop.create_future()
    closed.set_result(None)
    proto = mock.create_autospec(
        ResponseHandler, instance=True, should_close=should_close, closed=closed
    )
    proto.is_connected.return_value = True
    proto.transport = mock.Mock()
    return proto


async def _wait_queue_size(conn: BaseConnector, key: Any, size: int) -> None:
    for _ in range(200):
        if len(conn._waiters.get(key, ())) >= size:
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"waiter queue never reached {size}: {dict(conn._waiters)}")


async def test_checkout_carries_ownership_ticket(
    make_client_request: Any,
) -> None:
    loop = asyncio.get_running_loop()
    req = make_client_request("GET", URL("http://host:80"), loop=loop)
    key = req.connection_key
    conn = BaseConnector()
    proto = _mock_proto(loop, should_close=False)

    with mock.patch.object(
        conn, "_create_connection", autospec=True, spec_set=True, return_value=proto
    ):
        connection = await conn.connect(req, [], ClientTimeout())
        try:
            assert connection.ticket is not None
            assert connection.ticket.key == key
            assert connection.ticket.token is proto
            assert connection.protocol is proto
            assert len(conn._acquired) == 1
        finally:
            connection.release()

    assert not conn._acquired
    assert key in conn._conns
    await conn.close()


async def test_cancelled_woken_waiter_pumps_next_waiter(
    make_client_request: Any,
) -> None:
    """A waiter that is woken but cancelled before claiming the connection
    must hand the wakeup on to the next queued checkout instead of stranding it."""
    loop = asyncio.get_running_loop()
    req = make_client_request("GET", URL("http://host:80"), loop=loop)
    key = req.connection_key
    conn = BaseConnector(limit=1)
    held_proto = _mock_proto(loop, should_close=False)

    async def create_connection(req: Any, traces: Any, timeout: Any) -> ResponseHandler:
        await asyncio.sleep(0)
        return held_proto

    try:
        with mock.patch.object(
            conn,
            "_create_connection",
            autospec=True,
            spec_set=True,
            side_effect=create_connection,
        ):
            first = await conn.connect(req, [], ClientTimeout())
            assert first.protocol is held_proto

            second = asyncio.create_task(conn.connect(req, [], ClientTimeout()))
            third = asyncio.create_task(conn.connect(req, [], ClientTimeout()))
            await _wait_queue_size(conn, key, 2)

            # Release the sole slot: _release_waiter resolves the head waiter
            # (second) before that task resumes.
            first.release()
            # Cancel the head checkout in the same scheduler batch so its
            # cancellation lands at the already-resolved wait future.
            second.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await second
            for _ in range(10):
                await asyncio.sleep(0.01)

            assert second.done()
            successor = await asyncio.wait_for(third, timeout=2.0)
            try:
                assert successor.protocol is held_proto
                assert not conn._waiters
                assert len(conn._acquired) == 1
            finally:
                successor.close()
    finally:
        await conn.close()


async def test_dns_failure_during_create_wakes_queued_waiter(
    make_client_request: Any,
) -> None:
    loop = asyncio.get_running_loop()
    req = make_client_request("GET", URL("http://dns-fail:80"), loop=loop)
    key = req.connection_key
    conn = BaseConnector(limit=1)

    gate = asyncio.Event()
    entered = asyncio.Event()
    ready_proto = _mock_proto(loop)
    calls = 0

    async def create_connection(req: Any, traces: Any, timeout: Any) -> ResponseHandler:
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await gate.wait()
            raise ClientConnectorDNSError(key, socket.gaierror(-3, "no resolution"))
        await asyncio.sleep(0)
        return ready_proto

    try:
        with mock.patch.object(
            conn,
            "_create_connection",
            autospec=True,
            spec_set=True,
            side_effect=create_connection,
        ):
            # The first checkout owns the only slot and fails in DNS resolution.
            failing = asyncio.create_task(conn.connect(req, [], ClientTimeout()))
            await entered.wait()
            queued = asyncio.create_task(conn.connect(req, [], ClientTimeout()))
            await _wait_queue_size(conn, key, 1)

            gate.set()
            with pytest.raises(ClientConnectorDNSError):
                await failing

            # The queued waiter is woken by the failed checkout's slot release
            # and its creation now succeeds.
            connection = await asyncio.wait_for(queued, timeout=2.0)
            try:
                assert connection.protocol is ready_proto
                assert not conn._waiters
                assert len(conn._acquired) == 1
            finally:
                connection.close()
    finally:
        await conn.close()


async def test_connect_timeout_while_queued_keeps_queue_consistent(
    make_client_request: Any,
) -> None:
    loop = asyncio.get_running_loop()
    req = make_client_request("GET", URL("http://host:80"), loop=loop)
    key = req.connection_key
    conn = BaseConnector(limit=1)
    held_proto = _mock_proto(loop, should_close=False)

    async def create_connection(req: Any, traces: Any, timeout: Any) -> ResponseHandler:
        await asyncio.sleep(0)
        return held_proto

    try:
        with mock.patch.object(
            conn,
            "_create_connection",
            autospec=True,
            spec_set=True,
            side_effect=create_connection,
        ):
            first = await conn.connect(req, [], ClientTimeout())

            timed_out = asyncio.create_task(
                conn.connect(req, [], ClientTimeout(connect=0.05))
            )
            successor = asyncio.create_task(conn.connect(req, [], ClientTimeout()))
            await _wait_queue_size(conn, key, 2)

            with pytest.raises(asyncio.TimeoutError):
                await timed_out
            await asyncio.sleep(0.02)
            assert not successor.done()
            assert len(conn._waiters[key]) == 1

            first.release()
            connection = await asyncio.wait_for(successor, timeout=2.0)
            try:
                assert connection.protocol is held_proto
                assert not conn._waiters
            finally:
                connection.close()
    finally:
        await conn.close()


async def test_reuse_trace_failure_closes_orphaned_protocol(
    make_client_request: Any,
) -> None:
    loop = asyncio.get_running_loop()
    session = mock.Mock()
    trace_ctx = mock.Mock()
    on_reuse = mock.AsyncMock(side_effect=asyncio.CancelledError)
    trace_config = aiohttp.TraceConfig(
        trace_config_ctx_factory=mock.Mock(return_value=trace_ctx)
    )
    trace_config.on_connection_reuseconn.append(on_reuse)
    trace_config.freeze()
    traces = [Trace(session, trace_config, trace_config.trace_config_ctx())]

    req = make_client_request("GET", URL("http://host:80"), loop=loop)
    key = req.connection_key
    conn = BaseConnector()
    proto = _mock_proto(loop, should_close=False)
    conn._conns[key] = deque([(proto, loop.time())])

    with pytest.raises(asyncio.CancelledError):
        await conn.connect(req, traces, ClientTimeout())

    proto.close.assert_called_with()
    assert not conn._acquired
    assert key not in conn._acquired_per_host
    assert key not in conn._conns
    await conn.close()


async def test_concurrent_cancellations_leave_pool_usable() -> None:
    app = web.Application()

    async def handler(request: web.Request) -> web.Response:
        await asyncio.sleep(0.02)
        return web.json_response({"ok": True, "n": int(request.query.get("n", "0"))})

    app.router.add_get("/", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    conn = aiohttp.TCPConnector(limit=4, limit_per_host=4, keepalive_timeout=30)
    try:
        async with aiohttp.ClientSession(connector=conn) as session:
            url = f"http://127.0.0.1:{port}/"

            async def one(n: int, cancel: bool) -> None:
                task = asyncio.create_task(session.get(url, params={"n": n}))
                await asyncio.sleep(0.005 * (n % 5))
                if cancel:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                else:
                    async with await task as response:
                        await response.json()

            await asyncio.gather(*(one(i, cancel=(i % 2 == 0)) for i in range(24)))
            await asyncio.sleep(0.1)
            gc.collect()
            await asyncio.sleep(0.05)

            assert not conn._waiters
            assert len(conn._acquired) == 0

            async with session.get(url, params={"n": 99}) as response:
                assert await response.json() == {"ok": True, "n": 99}
    finally:
        await conn.close()
        await runner.cleanup()


async def test_streaming_cancellation_does_not_poison_pool() -> None:
    app = web.Application()

    async def stream(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        for i in range(100):
            await response.write(f"chunk-{i:03d}-".encode() * 8)
            await asyncio.sleep(0.01)
        return response

    async def echo(request: web.Request) -> web.json_response:
        return web.json_response({"ok": True})

    app.router.add_get("/stream", stream)
    app.router.add_get("/echo", echo)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    conn = aiohttp.TCPConnector(limit=3, keepalive_timeout=30)
    try:
        async with aiohttp.ClientSession(connector=conn) as session:
            for _ in range(8):
                async with session.get(f"http://127.0.0.1:{port}/stream") as response:

                    async def read_some() -> bytes:
                        return await response.content.read(256)

                    reader = asyncio.create_task(read_some())
                    await asyncio.sleep(0.03)
                    reader.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await reader
                await asyncio.sleep(0.01)

            await asyncio.sleep(0.1)
            gc.collect()
            await asyncio.sleep(0.05)
            assert not conn._waiters
            assert len(conn._acquired) == 0

            async with session.get(f"http://127.0.0.1:{port}/echo") as response:
                assert await response.json() == {"ok": True}
    finally:
        await conn.close()
        await runner.cleanup()
