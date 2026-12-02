"""Regression tests for staged response preparation/submission.

Covers the disconnect hardening of ``FileResponse``:

* Range/conditional/HEAD decisions are validated in the preparation phase
  before the body is submitted.
* A client disconnect cancels the tracked file body iterator and closes the
  file instead of draining the disk and trying to send an error response.
* Ordinary JSON/text responses and user-supplied cache headers are unchanged.
"""

from __future__ import annotations

import asyncio
import gc
import pathlib
from contextlib import suppress
from typing import Any
from unittest import mock

import pytest
from pytest_aiohttp import AiohttpClient, AiohttpRawServer

from aiohttp import hdrs, web
from aiohttp.http_writer import StreamWriter
from aiohttp.test_utils import make_mocked_request
from aiohttp.web_fileresponse import FileResponse
from aiohttp.web_protocol import RequestHandler


async def test_invalid_range_rejected_before_body_submitted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed Range is answered with 416 without submitting the file."""
    filepath = tmp_path / "file.bin"
    filepath.write_bytes(b"x" * 100)

    writer = mock.create_autospec(StreamWriter, spec_set=True, instance=True)
    request = make_mocked_request(
        "GET",
        "http://example.com/file.bin",
        headers={hdrs.RANGE: "bytes=not-a-range"},
        writer=writer,
    )
    response = FileResponse(filepath)
    sendfile = mock.AsyncMock()
    monkeypatch.setattr(response, "_sendfile", sendfile)

    result = await response.prepare(request)

    assert response.status == 416
    assert result is writer
    # The error response headers are committed...
    writer.send_headers.assert_called_once()
    # ...but the file body is never submitted.
    sendfile.assert_not_called()


async def test_body_iterator_cancelled_when_connection_lost(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The protocol's disconnect notification cancels the tracked body task."""
    filepath = tmp_path / "file.bin"
    filepath.write_bytes(b"x" * 16)

    request = make_mocked_request("GET", "http://example.com/file.bin")
    response = FileResponse(filepath)

    transfer_started = asyncio.Event()
    transfer_cancelled = asyncio.Event()

    async def blocking_sendfile(
        self: FileResponse,
        request: web.Request,
        fobj: Any,
        offset: int,
        count: int,
    ) -> None:
        transfer_started.set()
        try:
            # Simulate a transfer blocked on a slow/backpressured transport.
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            transfer_cancelled.set()
            raise

    monkeypatch.setattr(FileResponse, "_sendfile", blocking_sendfile)

    prepare_task = asyncio.create_task(response.prepare(request))
    await asyncio.wait_for(transfer_started.wait(), timeout=5.0)
    assert response._body_task is not None
    assert not response._body_task.done()

    # This is what RequestHandler.connection_lost() invokes.
    response._cancel_body(ConnectionResetError("Connection lost"))

    with pytest.raises(ConnectionResetError, match="Connection lost"):
        await asyncio.wait_for(prepare_task, timeout=5.0)
    await asyncio.wait_for(transfer_cancelled.wait(), timeout=5.0)
    assert response._body_task is None


async def test_json_text_and_cache_headers_remain_compatible(
    aiohttp_client: AiohttpClient,
) -> None:
    """Buffered JSON/text responses and existing cache headers pass through."""
    app = web.Application()

    async def json_handler(request: web.Request) -> web.Response:
        return web.json_response(
            {"ok": True},
            headers={hdrs.CACHE_CONTROL: "no-store", "X-Custom": "json"},
        )

    async def text_handler(request: web.Request) -> web.Response:
        return web.Response(
            text="hello",
            headers={hdrs.CACHE_CONTROL: "max-age=60", "X-Custom": "text"},
        )

    app.router.add_get("/json", json_handler)
    app.router.add_get("/text", text_handler)
    client = await aiohttp_client(app)

    async with client.get("/json") as resp:
        assert resp.status == 200
        assert resp.headers[hdrs.CONTENT_TYPE].startswith("application/json")
        assert resp.headers[hdrs.CACHE_CONTROL] == "no-store"
        assert resp.headers["X-Custom"] == "json"
        assert await resp.json() == {"ok": True}

    async with client.get("/text") as resp:
        assert resp.status == 200
        assert resp.headers[hdrs.CONTENT_TYPE].startswith("text/plain")
        assert resp.headers[hdrs.CACHE_CONTROL] == "max-age=60"
        assert resp.headers["X-Custom"] == "text"
        assert await resp.text() == "hello"


async def test_range_disconnect_stops_file_iteration_and_error_page(
    aiohttp_raw_server: AiohttpRawServer,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client dropping a mid-Range transfer stops disk reads and cleanup.

    The server must cancel the file body iterator, close the file, and not
    route the failure through the 500 error-response path.
    """
    monkeypatch.setattr("aiohttp.web_fileresponse.NOSENDFILE", True)

    big_file = tmp_path / "big.bin"
    big_file.write_bytes(b"abcdefgh01234567" * (256 * 1024))  # 4 MiB

    read_count = 0
    close_count = 0
    real_path_open = pathlib.Path.open

    class CountingFile:
        def __init__(self, fobj: Any) -> None:
            self._fobj = fobj

        def read(self, size: int = -1) -> bytes:
            nonlocal read_count
            read_count += 1
            return self._fobj.read(size)

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._fobj.seek(offset, whence)

        def close(self) -> None:
            nonlocal close_count
            close_count += 1
            return self._fobj.close()

        def fileno(self) -> int:
            return self._fobj.fileno()

    def counting_open(self: pathlib.Path, *args: Any, **kwargs: Any) -> Any:
        if self == big_file:
            return CountingFile(real_path_open(self, *args, **kwargs))
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", counting_open)

    error_page_calls: list[Any] = []
    original_handle_error = RequestHandler.handle_error

    def spy_handle_error(self: RequestHandler, *args: Any, **kwargs: Any) -> Any:
        error_page_calls.append((args, kwargs))
        return original_handle_error(self, *args, **kwargs)

    monkeypatch.setattr(RequestHandler, "handle_error", spy_handle_error)

    async def handler(request: web.Request) -> web.StreamResponse:
        return FileResponse(big_file, chunk_size=4096)

    server = await aiohttp_raw_server(handler)
    runner = server.runner
    assert runner is not None
    server_impl = runner.server
    assert server_impl is not None

    loop = asyncio.get_running_loop()
    loop_exception_contexts: list[dict[str, Any]] = []
    original_exception_handler = loop.get_exception_handler()
    loop.set_exception_handler(
        lambda _loop, context: loop_exception_contexts.append(context)
    )

    reader: asyncio.StreamReader | None = None
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.open_connection(server.host, server.port)
        writer.write(
            b"GET /big HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Range: bytes=0-\r\n"
            b"Connection: close\r\n\r\n"
        )
        await writer.drain()

        headers = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        assert headers.startswith(b"HTTP/1.1 206 Partial Content")
        assert b"Content-Range: bytes 0-" in headers

        # Let at least one body chunk arrive, then abandon the connection.
        await asyncio.wait_for(reader.read(4096), timeout=5.0)
        writer.close()
        with suppress(ConnectionError, RuntimeError):
            await writer.wait_closed()
        writer = None

        # The body iterator must be cancelled and the file closed promptly.
        async def wait_for_close() -> None:
            while close_count == 0:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_close(), timeout=5.0)
        reads_at_close = read_count

        # No further disk reads may happen after the iterator is cancelled.
        await asyncio.sleep(0.3)
        assert read_count == reads_at_close

        # Give the protocol task time to finish and release the connection.
        for _ in range(50):
            if not server_impl.connections:
                break
            await asyncio.sleep(0.02)
        gc.collect()
        await asyncio.sleep(0.1)

        assert not server_impl.connections
        assert error_page_calls == []
        assert loop_exception_contexts == []
    finally:
        loop.set_exception_handler(original_exception_handler)
        if writer is not None:
            writer.close()
            with suppress(ConnectionError, RuntimeError):
                await writer.wait_closed()
        # Ensure any pending executor close / tasks settle before teardown.
        gc.collect()
        await asyncio.sleep(0.05)
