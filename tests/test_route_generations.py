import asyncio
from collections.abc import Awaitable, Callable

import pytest

from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from aiohttp.web_urldispatcher import PlainResource, RouteGeneration


def make_handler() -> Callable[[web.Request], Awaitable[web.StreamResponse]]:
    async def handler(request: web.Request) -> web.StreamResponse:
        return web.Response()

    return handler


@pytest.fixture
def app() -> web.Application:
    return web.Application()


@pytest.fixture
def router() -> web.UrlDispatcher:
    return web.UrlDispatcher()


def test_publish_initial_generation(router: web.UrlDispatcher) -> None:
    router.add_get("/initial", make_handler())
    assert router.current_generation is None

    router.freeze()
    # Freezing alone only locks the router; the first view is published once
    # the application has finished propagating sub-app prefixes.
    assert router.current_generation is None

    generation = router.publish_initial_generation()
    assert isinstance(generation, RouteGeneration)
    assert generation.id == 1
    assert router.generations == (generation,)
    assert len(generation.resources) == 1


def test_publish_initial_generation_is_idempotent(
    router: web.UrlDispatcher,
) -> None:
    router.freeze()
    first = router.publish_initial_generation()
    assert router.publish_initial_generation() is first


def test_publish_generation_hot_adds_routes(router: web.UrlDispatcher) -> None:
    router.add_get("/initial", make_handler())
    router.freeze()
    router.publish_initial_generation()
    first = router.current_generation
    assert first is not None

    new_resource = PlainResource("/added")
    new_resource.add_route("GET", make_handler())
    second = router.publish_generation([new_resource])

    assert second is not first
    assert second.id == first.id + 1
    assert router.current_generation is second
    assert router.generations == (first, second)

    # Both the old and the new resources are reachable through the new view.
    assert [r.canonical for r in second.resources] == ["/initial", "/added"]
    # The frozen first generation keeps its original snapshot.
    assert [r.canonical for r in first.resources] == ["/initial"]


async def test_resolve_uses_current_generation(router: web.UrlDispatcher) -> None:
    router.add_get("/initial", make_handler())
    router.freeze()
    router.publish_initial_generation()

    request = make_mocked_request("GET", "/initial")
    match_info = await router.resolve(request)
    assert not isinstance(match_info.http_exception, web.HTTPException)

    new_resource = PlainResource("/added")
    new_resource.add_route("GET", make_handler())
    router.publish_generation([new_resource])

    added = make_mocked_request("GET", "/added")
    match_info = await router.resolve(added)
    assert match_info.http_exception is None


async def test_old_generation_snapshot_does_not_see_new_routes(
    router: web.UrlDispatcher,
) -> None:
    router.add_get("/initial", make_handler())
    router.freeze()
    router.publish_initial_generation()
    first = router.current_generation
    assert first is not None

    new_resource = PlainResource("/added")
    new_resource.add_route("GET", make_handler())
    router.publish_generation([new_resource])

    # Resolving directly against the frozen snapshot never picks up later
    # additions, so a request started before the publication stays consistent.
    match_dict, allowed = await first.resolve(make_mocked_request("GET", "/added"))
    assert match_dict is None
    assert allowed == set()


def test_publish_without_resources_creates_new_view(
    router: web.UrlDispatcher,
) -> None:
    router.freeze()
    router.publish_initial_generation()
    first = router.current_generation
    second = router.publish_generation()
    assert second is not first
    assert router.current_generation is second


def test_direct_registration_still_rejected_when_frozen(
    router: web.UrlDispatcher,
) -> None:
    router.freeze()
    router.publish_initial_generation()
    with pytest.raises(RuntimeError):
        router.add_get("/late", make_handler())


def test_duplicate_named_resource_hot_add_rejected(
    router: web.UrlDispatcher,
) -> None:
    router.add_get("/initial", make_handler(), name="named")
    router.freeze()
    router.publish_initial_generation()

    duplicate = PlainResource("/other", name="named")
    duplicate.add_route("GET", make_handler())
    with pytest.raises(ValueError):
        router.publish_generation([duplicate])

    # Nothing was published after the failed registration.
    assert len(router.generations) == 1


async def test_in_flight_tracks_full_request_lifecycle(
    app: web.Application,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_handler(request: web.Request) -> web.Response:
        entered.set()
        await release.wait()
        return web.Response()

    app.router.add_get("/slow", slow_handler)
    app.freeze()
    generation = app.router.current_generation
    assert generation is not None
    assert generation.in_flight == 0

    task = asyncio.ensure_future(app._handle(make_mocked_request("GET", "/slow")))
    await entered.wait()
    # The request stays counted while its handler is still running.
    assert generation.in_flight == 1

    release.set()
    await task
    assert generation.in_flight == 0


async def test_in_flight_decremented_when_handler_raises(
    app: web.Application,
) -> None:
    async def failing_handler(request: web.Request) -> web.Response:
        raise RuntimeError("boom")

    app.router.add_get("/fail", failing_handler)
    app.freeze()
    generation = app.router.current_generation
    assert generation is not None

    with pytest.raises(RuntimeError):
        await app._handle(make_mocked_request("GET", "/fail"))
    assert generation.in_flight == 0


async def test_in_flight_not_counted_for_404(app: web.Application) -> None:
    app.freeze()
    generation = app.router.current_generation
    assert generation is not None

    # Unmatched requests never get a handler, so they are not held in flight.
    with pytest.raises(web.HTTPNotFound):
        await app._handle(make_mocked_request("GET", "/missing"))
    assert generation.in_flight == 0


async def test_normalize_path_probe_does_not_leak_in_flight() -> None:
    # normalize_path_middleware probes alternative paths internally; those
    # probes must not inflate the generation's in-flight counter.
    app = web.Application(middlewares=[web.normalize_path_middleware()])
    app.router.add_get("/folder/", make_handler())
    app.freeze()
    generation = app.router.current_generation
    assert generation is not None

    # A request without the trailing slash triggers an internal probe.
    with pytest.raises(web.HTTPPermanentRedirect):
        await app._handle(make_mocked_request("GET", "/folder"))
    assert generation.in_flight == 0


async def test_shutdown_generations_runs_callbacks_in_reverse_order(
    router: web.UrlDispatcher,
) -> None:
    events: list[int] = []

    async def cb(gen_id: int) -> None:
        events.append(gen_id)

    router.add_generation_cleanup_callback(lambda: cb(1))
    router.freeze()
    router.publish_initial_generation()
    first = router.current_generation
    assert first is not None

    router.add_generation_cleanup_callback(lambda: cb(2))
    second = router.publish_generation()
    second.add_cleanup_callback(lambda: cb(3))

    await router.shutdown_generations()

    # Newest generation first; within a generation, reverse registration.
    assert events == [3, 2, 1]
    assert router.generations == ()
    assert router.current_generation is None
    assert first.closed
    assert second.closed


async def test_shutdown_generations_waits_for_drain(
    router: web.UrlDispatcher,
) -> None:
    router.freeze()
    router.publish_initial_generation()
    generation = router.current_generation
    assert generation is not None
    generation.in_flight = 1

    shutdown = asyncio.ensure_future(router.shutdown_generations())
    # Let the shutdown reach the drain wait.
    await asyncio.sleep(0)
    assert not shutdown.done()

    generation.in_flight = 0
    await asyncio.sleep(0)
    await shutdown
    assert generation.closed


async def test_shutdown_generations_idempotent(router: web.UrlDispatcher) -> None:
    router.freeze()
    router.publish_initial_generation()
    generation = router.current_generation
    assert generation is not None

    await router.shutdown_generations()
    # The second call has no generations left and must not raise.
    await router.shutdown_generations()


async def test_cleanup_callback_error_aggregated(router: web.UrlDispatcher) -> None:
    async def bad() -> None:
        raise ValueError("boom")

    router.add_generation_cleanup_callback(bad)
    router.freeze()
    router.publish_initial_generation()

    with pytest.raises(ValueError, match="boom"):
        await router.shutdown_generations()


def test_callback_after_shutdown_rejected(router: web.UrlDispatcher) -> None:
    router.freeze()
    router.publish_initial_generation()
    generation = router.current_generation
    assert generation is not None
    generation._closed = True

    async def cb() -> None:
        pass

    with pytest.raises(RuntimeError):
        generation.add_cleanup_callback(cb)


def test_hot_added_resource_is_frozen(router: web.UrlDispatcher) -> None:
    resource = PlainResource("")
    resource.add_route("GET", make_handler())
    router.register_resource(resource)
    router.freeze()
    router.publish_initial_generation()
    assert resource._path == "/"

    added = PlainResource("")
    added.add_route("GET", make_handler())
    router.publish_generation([added])
    assert added._path == "/"


def test_generation_tracks_subapp_resource(
    router: web.UrlDispatcher, app: web.Application
) -> None:
    subapp = web.Application()
    subapp.router.add_get("/child", make_handler())
    app.add_subapp("/parent", subapp)
    app.freeze()

    generation = app.router.current_generation
    assert generation is not None
    assert len(generation.resources) == 1


async def test_subapp_routes_resolve_through_generation(
    app: web.Application,
) -> None:
    subapp = web.Application()
    subapp.router.add_get("/child", make_handler())
    app.add_subapp("/parent", subapp)
    app.freeze()

    match_info = await app.router.resolve(make_mocked_request("GET", "/parent/child"))
    assert match_info.http_exception is None


async def test_nested_subapp_routes_resolve_after_freeze(
    app: web.Application,
) -> None:
    # A parent propagating its prefix into a sub-application that already
    # contains another sub-application must not leave a stale generation
    # snapshot behind (regression: nested routes returned 404).
    subapp1 = web.Application()
    subapp2 = web.Application()
    subapp2.router.add_get("/to", make_handler())
    subapp1.add_subapp("/b/", subapp2)
    app.add_subapp("/a/", subapp1)
    app.freeze()

    match_info = await app.router.resolve(make_mocked_request("GET", "/a/b/to"))
    assert match_info.http_exception is None


async def test_nested_subapp_counts_in_flight_once(app: web.Application) -> None:
    # Resolving through nested sub-applications must count the request once,
    # against the outermost generation, never once per router level.
    subapp1 = web.Application()
    subapp2 = web.Application()
    subapp2.router.add_get("/to", make_handler())
    subapp1.add_subapp("/b/", subapp2)
    app.add_subapp("/a/", subapp1)
    app.freeze()

    outer = app.router.current_generation
    inner = subapp2.router.current_generation
    assert outer is not None and inner is not None

    await app._handle(make_mocked_request("GET", "/a/b/to"))

    assert outer.in_flight == 0
    assert inner.in_flight == 0


async def test_prefixed_resource_compatible_with_generations(
    router: web.UrlDispatcher,
) -> None:
    import pathlib

    import aiohttp

    router.add_static("/static", pathlib.Path(aiohttp.__file__).parent)
    router.freeze()
    router.publish_initial_generation()
    generation = router.current_generation
    assert generation is not None

    match_info = await router.resolve(make_mocked_request("GET", "/static/x.png"))
    # The static resource matches; the file does not need to exist.
    assert match_info.http_exception is None


async def test_hot_add_served_over_http(aiohttp_server, aiohttp_client) -> None:
    async def initial_handler(request: web.Request) -> web.Response:
        return web.Response(text="initial")

    app = web.Application()
    app.router.add_get("/initial", initial_handler)
    server = await aiohttp_server(app)
    client = await aiohttp_client(server)

    resp = await client.get("/initial")
    assert resp.status == 200
    assert await resp.text() == "initial"

    # The app is frozen now; a direct add is refused.
    with pytest.raises(RuntimeError):
        app.router.add_get("/late", make_handler())

    async def late_handler(request: web.Request) -> web.Response:
        return web.Response(text="late")

    resource = web.PlainResource("/late")
    resource.add_route("GET", late_handler)
    app.router.publish_generation([resource])

    resp = await client.get("/late")
    assert resp.status == 200
    assert await resp.text() == "late"
    # The previous generation's route stays reachable.
    resp = await client.get("/initial")
    assert resp.status == 200


async def test_runner_cleanup_shuts_generations_down_in_reverse(
    aiohttp_server,
) -> None:
    events: list[int] = []

    async def cb(gen_id: int) -> None:
        events.append(gen_id)

    app = web.Application()
    app.router.add_generation_cleanup_callback(lambda: cb(1))
    server = await aiohttp_server(app)

    app.router.add_generation_cleanup_callback(lambda: cb(2))
    app.router.publish_generation()
    app.router.add_generation_cleanup_callback(lambda: cb(3))
    app.router.publish_generation()

    await server.close()

    assert events == [3, 2, 1]
    assert app.router.generations == ()


async def test_custom_router_without_generation_support() -> None:
    # A third-party AbstractRouter keeps working: the default base-class
    # generation hooks are no-ops and _handle never touches generation state.
    from aiohttp.abc import AbstractMatchInfo, AbstractRouter
    from aiohttp.web_urldispatcher import _default_expect_handler

    class _StaticMatchInfo(AbstractMatchInfo):
        __slots__ = ("_apps", "_frozen")

        def __init__(self) -> None:
            self._apps: list[web.Application] = []
            self._frozen = False

        @property
        def handler(self):
            return make_handler()

        @property
        def expect_handler(self):
            return _default_expect_handler

        @property
        def http_exception(self):
            return None

        def get_info(self):
            return {}

        @property
        def apps(self):
            return tuple(self._apps)

        def add_app(self, app: web.Application) -> None:
            if self._frozen:
                raise RuntimeError("frozen")
            self._apps.insert(0, app)

        def freeze(self) -> None:
            self._frozen = True

    class _PlainRouter(AbstractRouter):
        async def resolve(self, request):
            return _StaticMatchInfo()

    app = web.Application()
    app._router = _PlainRouter()
    app.freeze()  # base-class publish_initial_generation is a no-op

    resp = await app._handle(make_mocked_request("GET", "/anything"))
    assert resp.status == 200
    # Runner shutdown must not fail on the no-op base hook.
    await app.router.shutdown_generations()
