"""URI-SAN check for mutual TLS. uvicorn hands the app no peer certificate, so the protocol reads it after the handshake."""

from uvicorn.protocols.http.h11_impl import H11Protocol

from citesearch.errors_http import error_response


def peer_uri_sans(transport) -> frozenset[str]:
    """getpeercert() is filled only when the handshake verified a client certificate."""
    ssl_object = transport.get_extra_info("ssl_object")
    cert = (ssl_object.getpeercert() if ssl_object else None) or {}
    return frozenset(value for kind, value in cert.get("subjectAltName", ()) if kind == "URI")


async def _forbidden(scope, receive, send) -> None:
    await error_response(403, "forbidden")(scope, receive, send)


def san_protocol(allowed_sans) -> type[H11Protocol]:
    """A connection whose certificate has none of the allowed URI SANs gets 403 on every request; healthz and readyz too, as the handshake already needs a certificate."""

    class SanProtocol(H11Protocol):
        allowed = frozenset(allowed_sans)

        def connection_made(self, transport) -> None:  # type: ignore[override]
            super().connection_made(transport)
            if peer_uri_sans(transport).isdisjoint(self.allowed):
                self.app = _forbidden

    return SanProtocol
