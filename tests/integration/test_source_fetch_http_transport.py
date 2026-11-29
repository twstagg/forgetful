"""HTTP transport behaviour: address guard, redirect handling and the size cap.

Requests go to a mock httpx transport and names resolve through a stub resolver, so the
suite never touches the network or DNS.
"""
import httpx
import pytest

from app.repositories.fetching.http_transport import HttpPageTransport
from app.repositories.fetching.transport import TransportFailure

PAGE = b"<html><body><p>page</p></body></html>"


def _transport(handler, resolver=None, **kwargs) -> HttpPageTransport:
    async def resolve_public(host: str) -> list[str]:
        return ["93.184.216.34"]

    return HttpPageTransport(
        transport=httpx.MockTransport(handler),
        resolver=resolver or resolve_public,
        **kwargs,
    )


@pytest.mark.parametrize("url,address,reason", [
    ("http://127.0.0.1/page", "127.0.0.1", "loopback"),
    ("http://localhost/page", "127.0.0.1", "loopback"),
    ("http://10.1.2.3/page", "10.1.2.3", "private"),
    ("http://192.168.0.5/page", "192.168.0.5", "private"),
    ("http://169.254.169.254/latest/meta-data/", "169.254.169.254", "link-local"),
    ("http://[::1]/page", "::1", "loopback"),
    ("http://[fd00::1]/page", "fd00::1", "private"),
])
async def test_private_and_reserved_destinations_are_refused(url, address, reason):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, content=PAGE)

    async def resolve(host):
        return [address]

    transport = _transport(handler, resolver=resolve)

    response = await transport.get(url)

    assert response.failure is TransportFailure.BLOCKED_ADDRESS
    assert reason in (response.detail or "")
    assert calls == []


async def test_public_host_is_requested():
    async def resolve(host):
        return ["93.184.216.34"]

    transport = _transport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/html"}, content=PAGE,
        ),
        resolver=resolve,
    )

    response = await transport.get("https://example.test/page")

    assert response.ok
    assert response.status_code == 200
    assert response.content_type == "text/html"
    assert response.body == PAGE


async def test_private_addresses_can_be_permitted_by_configuration():
    transport = _transport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/html"}, content=PAGE,
        ),
        resolver=lambda host: _async(["127.0.0.1"]),
        allow_private_addresses=True,
    )

    response = await transport.get("http://127.0.0.1/page")

    assert response.ok
    assert response.status_code == 200


async def test_redirect_hop_to_a_private_address_is_refused():
    def handler(request):
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "http://10.0.0.9/secret"})
        return httpx.Response(200, content=PAGE)

    transport = _transport(handler)

    response = await transport.get("https://example.test/start")

    assert response.failure is TransportFailure.BLOCKED_ADDRESS
    assert "10.0.0.9" in (response.detail or "")


async def test_redirects_are_followed_and_the_final_url_reported():
    def handler(request):
        if request.url.path == "/start":
            return httpx.Response(301, headers={"location": "/final"})
        return httpx.Response(
            200, headers={"content-type": "text/html; charset=utf-8"}, content=PAGE,
        )

    transport = _transport(handler)

    response = await transport.get("https://example.test/start")

    assert response.ok
    assert response.url == "https://example.test/final"


async def test_redirect_loop_stops_at_the_cap():
    transport = _transport(
        lambda request: httpx.Response(307, headers={"location": request.url.path}),
        max_redirects=2,
    )

    response = await transport.get("https://example.test/loop")

    assert response.failure is TransportFailure.TOO_MANY_REDIRECTS


async def test_body_over_the_cap_is_truncated_not_read_whole():
    big = b"<html><body><p>" + b"x" * 5000 + b"</p></body></html>"
    transport = _transport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/html"}, content=big,
        ),
        max_bytes=1000,
    )

    response = await transport.get("https://example.test/big")

    assert response.ok
    assert response.body_truncated is True
    assert len(response.body) <= 1000


async def test_connection_failure_is_a_failure_kind():
    transport = _transport(lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused")))

    response = await transport.get("https://example.test/page")

    assert response.failure is TransportFailure.NETWORK_ERROR
    assert "ConnectError" in (response.detail or "")


async def test_read_timeout_is_a_failure_kind():
    transport = _transport(lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("slow")))

    response = await transport.get("https://example.test/page")

    assert response.failure is TransportFailure.TIMEOUT


async def test_declared_charset_is_reported():
    transport = _transport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/html; charset=iso-8859-1"},
            content="<p>Müller</p>".encode("iso-8859-1"),
        ),
    )

    response = await transport.get("https://example.test/page")

    assert response.charset == "iso-8859-1"
    assert response.content_type == "text/html"


def _async(value):
    async def inner(*_args):
        return value
    return inner
