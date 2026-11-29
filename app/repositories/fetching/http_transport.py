"""Default transport: HTTP over httpx, one request per redirect hop.

Redirects are followed here rather than by httpx so each hop can be checked before it is
requested. Karakeep's own crawler does the same thing for the same reason: a server that
fetches URLs supplied by callers must not be talked into reaching loopback, link-local or
private addresses, and a redirect is the obvious way to try.
"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable

import httpx

from app.config.settings import settings
from app.repositories.fetching.transport import (
    TransportFailure,
    TransportResponse,
)

_CHUNK_SIZE = 65_536
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
Resolver = Callable[[str], Awaitable[list[str]]]


class HttpPageTransport:
    """Fetches bytes over HTTP with a size cap, a deadline and an address guard."""

    def __init__(
        self,
        user_agent: str | None = None,
        timeout_seconds: float | None = None,
        max_bytes: int | None = None,
        max_redirects: int | None = None,
        allow_private_addresses: bool | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: Resolver | None = None,
    ):
        """Configure the transport.

        Args:
            user_agent: User agent sent with every hop.
            timeout_seconds: Deadline for the whole request, including the body.
            max_bytes: Body cap per response; a larger body is reported as truncated.
            max_redirects: Hops to follow before reporting too many redirects.
            allow_private_addresses: Permit loopback, link-local, private and reserved
                destinations. Off by default, because the caller of a hosted instance is
                not necessarily the owner of the network the server sits in.
            transport: httpx transport; tests inject a mock here.
            resolver: Hostname resolver; tests inject a stub to keep DNS out of the suite.
        """
        self.user_agent = user_agent or settings.SOURCE_FETCH_USER_AGENT
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None
            else settings.SOURCE_FETCH_TIMEOUT_SECONDS
        )
        self.max_bytes = max_bytes if max_bytes is not None else settings.SOURCE_FETCH_MAX_BYTES
        self.max_redirects = (
            max_redirects if max_redirects is not None else settings.SOURCE_FETCH_MAX_REDIRECTS
        )
        self.allow_private_addresses = (
            allow_private_addresses if allow_private_addresses is not None
            else settings.SOURCE_FETCH_ALLOW_PRIVATE_ADDRESSES
        )
        self._transport = transport
        self._resolve = resolver or _system_resolver
        self._timeout = httpx.Timeout(self.timeout_seconds)

    async def get(self, url: str) -> TransportResponse:
        """Request one URL, following redirects and validating each destination."""
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml;q=0.9,text/plain;q=0.5,*/*;q=0.1",
            "Accept-Language": "en;q=0.9,*;q=0.5",
        }
        current = url
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                follow_redirects=False,
                timeout=self._timeout,
                headers=headers,
            ) as client:
                for _hop in range(self.max_redirects + 1):
                    blocked = await self._address_refusal(current)
                    if blocked is not None:
                        return TransportResponse(
                            url=current,
                            failure=TransportFailure.BLOCKED_ADDRESS,
                            detail=blocked,
                        )
                    response = await self._request(client, current)
                    if isinstance(response, TransportResponse):
                        return response
                    if response.status_code in _REDIRECT_STATUSES:
                        location = response.headers.get("location")
                        await response.aclose()
                        if not location:
                            return TransportResponse(
                                url=current,
                                status_code=response.status_code,
                                detail="redirect without a location header",
                            )
                        current = str(httpx.URL(current).join(location))
                        continue
                    return await self._read(response, current)
                return TransportResponse(
                    url=current,
                    failure=TransportFailure.TOO_MANY_REDIRECTS,
                    detail=f"stopped after {self.max_redirects} redirects",
                )
        except httpx.TimeoutException:
            return TransportResponse(
                url=current,
                failure=TransportFailure.TIMEOUT,
                detail=f"no complete response within {self.timeout_seconds:g}s",
            )
        except httpx.HTTPError as exc:
            return TransportResponse(
                url=current,
                failure=TransportFailure.NETWORK_ERROR,
                detail=f"{type(exc).__name__}: {exc!s}"[:300],
            )

    async def _request(self, client: httpx.AsyncClient, url: str):
        """Open a streaming request, or return a failure response."""
        request = client.build_request("GET", url)
        return await client.send(request, stream=True)

    async def _read(self, response: httpx.Response, url: str) -> TransportResponse:
        try:
            body, truncated = await _read_capped(response, self.max_bytes)
            content_type = response.headers.get("content-type")
            media_type = (
                content_type.split(";", 1)[0].strip().lower() if content_type else None
            )
            return TransportResponse(
                url=str(response.url),
                status_code=response.status_code,
                content_type=media_type or None,
                charset=response.charset_encoding,
                body=body,
                body_truncated=truncated,
            )
        finally:
            await response.aclose()

    async def _address_refusal(self, url: str) -> str | None:
        """Return a reason when the destination must not be contacted."""
        if self.allow_private_addresses:
            return None
        host = httpx.URL(url).host
        if not host:
            return "URL has no host"
        addresses = await self._addresses(host)
        if not addresses:
            # Cannot resolve: let the request itself fail and be reported as a network
            # error, which says more than a blocked address would.
            return None
        for address in addresses:
            reason = _disallowed_address_reason(address)
            if reason is not None:
                return f"{host} resolves to {address}, which is {reason}"
        return None

    async def _addresses(self, host: str) -> list[str]:
        try:
            return [str(ipaddress.ip_address(host))]
        except ValueError:
            pass
        try:
            return await self._resolve(host)
        except OSError:
            return []


def _disallowed_address_reason(address: str) -> str | None:
    try:
        parsed = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return None
    if parsed.is_loopback:
        return "a loopback address"
    if parsed.is_link_local:
        return "a link-local address"
    if parsed.is_private:
        return "a private address"
    if parsed.is_reserved or parsed.is_multicast or parsed.is_unspecified:
        return "a reserved address"
    return None


async def _read_capped(
    response: httpx.Response, max_bytes: int,
) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes(_CHUNK_SIZE):
        total += len(chunk)
        if total > max_bytes:
            return b"".join(chunks), True
        chunks.append(chunk)
    return b"".join(chunks), False


async def _system_resolver(host: str) -> list[str]:
    infos = await asyncio.to_thread(
        socket.getaddrinfo, host, None, socket.AF_UNSPEC, socket.SOCK_STREAM,
    )
    return sorted({str(info[4][0]) for info in infos})
