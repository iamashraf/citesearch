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


def _is_documents(path: str) -> bool:
    return path == "/v1/documents" or path.startswith("/v1/documents/")


def san_protocol(read_sans, ingest_sans=()) -> type[H11Protocol]:
    """Peer SANs are read once per connection, the route group is judged per request. Documents routes need an ingest SAN, probes either, everything else a read SAN. Anything else gets 403, healthz too, as the handshake already needs a certificate."""

    class SanProtocol(H11Protocol):
        allowed = frozenset(read_sans)
        ingest_allowed = frozenset(ingest_sans)

        def connection_made(self, transport) -> None:  # type: ignore[override]
            super().connection_made(transport)
            peer, app = peer_uri_sans(transport), self.app

            async def checked(scope, receive, send) -> None:
                path = scope["path"]
                if path in ("/healthz", "/readyz"):
                    allowed = self.allowed | self.ingest_allowed
                else:
                    allowed = self.ingest_allowed if _is_documents(path) else self.allowed
                await (app if not peer.isdisjoint(allowed) else _forbidden)(scope, receive, send)

            self.app = checked

    return SanProtocol
