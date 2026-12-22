import datetime
import ssl
import threading
import time
from ipaddress import ip_address

import httpx
import pytest
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from citesearch.mtls import san_protocol

ALLOWED = "spiffe://synapse.internal/knowledge"
INGEST = "spiffe://synapse.internal/ingest"
OTHER = "spiffe://synapse.internal/other"


def _issue(subject, issuer_name, issuer_key, sans, ca=False):
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.UTC)
    builder = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)]))
        .issuer_name(issuer_name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key((issuer_key or key).public_key()), critical=False)
    )
    if ca:
        builder = builder.add_extension(
            x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True
        )
    if sans:
        builder = builder.add_extension(x509.SubjectAlternativeName(sans), critical=False)
    return key, builder.sign(issuer_key or key, hashes.SHA256())


def _write(tmp_path, name, key, cert):
    (tmp_path / f"{name}.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (tmp_path / f"{name}.key").write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    return str(tmp_path / f"{name}.pem"), str(tmp_path / f"{name}.key")


@pytest.fixture
def pki(tmp_path):
    ca_key, ca = _issue("test-ca", x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-ca")]), None, [], ca=True)
    files = {"ca": _write(tmp_path, "ca", ca_key, ca)[0]}
    server_sans = [x509.DNSName("localhost"), x509.IPAddress(ip_address("127.0.0.1"))]
    files["server"] = _write(tmp_path, "server", *_issue("server", ca.subject, ca_key, server_sans))
    for name, uri in (("allowed", ALLOWED), ("ingest", INGEST), ("other", OTHER)):
        files[name] = _write(tmp_path, name, *_issue(name, ca.subject, ca_key, [x509.UniformResourceIdentifier(uri)]))
    files["nosan"] = _write(tmp_path, "nosan", *_issue("nosan", ca.subject, ca_key, []))
    return files


@pytest.fixture
def serve(pki):
    """A real TLS server on an ephemeral loopback port, requiring a client certificate and checking the URI SAN."""
    import socket

    async def probe(request):
        return JSONResponse({"ok": True})

    routes = [Route(path, probe) for path in ("/healthz", "/readyz", "/v1/capabilities", "/v1/documents", "/v1/documents/abc", "/v1/documentsx", "/v1/unknown")]
    app = Starlette(routes=[*routes, Route("/v1/ground", probe, methods=["POST"])])
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    certfile, keyfile = pki["server"]
    config = uvicorn.Config(
        app, ssl_certfile=certfile, ssl_keyfile=keyfile, ssl_ca_certs=pki["ca"], ssl_cert_reqs=ssl.CERT_REQUIRED,
        http=san_protocol(frozenset({ALLOWED}), frozenset({INGEST})), log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started
    yield f"https://localhost:{sock.getsockname()[1]}"
    server.should_exit = True
    thread.join(10)
    sock.close()


def _client(pki, who):
    context = ssl.create_default_context(cafile=pki["ca"])
    if who:
        context.load_cert_chain(*pki[who])
    return httpx.Client(verify=context, timeout=10)


@pytest.mark.allow_network
def test_a_client_with_an_allowed_uri_san_is_served(serve, pki):
    with _client(pki, "allowed") as client:
        assert client.get(f"{serve}/healthz").status_code == 200
        assert client.post(f"{serve}/v1/ground").status_code == 200


@pytest.mark.allow_network
@pytest.mark.parametrize("who", ["other", "nosan"])
def test_a_valid_certificate_with_another_or_no_uri_san_gets_403_in_the_standard_body(serve, pki, who):
    with _client(pki, who) as client:
        for response in (client.get(f"{serve}/healthz"), client.post(f"{serve}/v1/ground")):
            assert response.status_code == 403
            assert response.json() == {"error": "forbidden"}


@pytest.mark.allow_network
def test_a_client_without_a_certificate_is_reset_at_the_handshake(serve, pki):
    with _client(pki, None) as client, pytest.raises(httpx.TransportError):
        client.get(f"{serve}/healthz")


@pytest.mark.allow_network
def test_a_second_request_on_the_same_connection_is_checked_too(serve, pki):
    with _client(pki, "other") as client:
        assert [client.get(f"{serve}/healthz").status_code for _ in range(2)] == [403, 403]


READ_PATHS = ["/v1/ground", "/v1/capabilities", "/v1/unknown", "/v1/documentsx"]
DOCUMENT_PATHS = ["/v1/documents", "/v1/documents/abc"]
PROBES = ["/healthz", "/readyz"]


def _status(client, base, path):
    return (client.post if path == "/v1/ground" else client.get)(f"{base}{path}").status_code


@pytest.mark.allow_network
@pytest.mark.parametrize(
    ("who", "expected"),
    [
        ("allowed", {"read": 200, "documents": 403, "probes": 200}),
        ("ingest", {"read": 403, "documents": 200, "probes": 200}),
        ("other", {"read": 403, "documents": 403, "probes": 403}),
        ("nosan", {"read": 403, "documents": 403, "probes": 403}),
    ],
)
def test_each_route_group_admits_only_its_own_identity(serve, pki, who, expected):
    with _client(pki, who) as client:
        assert {_status(client, serve, p) for p in READ_PATHS} == {expected["read"]}
        assert {_status(client, serve, p) for p in DOCUMENT_PATHS} == {expected["documents"]}
        assert {_status(client, serve, p) for p in PROBES} == {expected["probes"]}


@pytest.mark.allow_network
def test_a_keep_alive_connection_is_checked_per_request_not_per_connection(serve, pki):
    with _client(pki, "ingest") as client:
        order = ["/v1/documents", "/v1/ground", "/healthz", "/v1/documents/abc", "/v1/capabilities", "/readyz"]
        assert [_status(client, serve, p) for p in order] == [200, 403, 200, 200, 403, 200]
    with _client(pki, "allowed") as client:
        order = ["/v1/ground", "/v1/documents", "/readyz", "/v1/capabilities", "/v1/documents/abc"]
        assert [_status(client, serve, p) for p in order] == [200, 403, 200, 200, 403]


def _upgrade_status(pki, who, base_port, path):
    """The status line of a raw WebSocket upgrade over TLS with the identity's certificate."""
    import socket

    context = ssl.create_default_context(cafile=pki["ca"])
    context.load_cert_chain(*pki[who])
    with socket.create_connection(("127.0.0.1", base_port), timeout=10) as raw, context.wrap_socket(raw, server_hostname="localhost") as tls:
        tls.sendall(
            f"GET {path} HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
        )
        return tls.recv(4096).split(b"\r\n", 1)[0].decode()


@pytest.fixture
def serve_ws(pki):
    """A WebSocket-capable toy route behind the options 'citesearch serve' builds for mutual TLS with read and ingest SANs."""
    import socket

    from starlette.routing import WebSocketRoute

    from citesearch.cli import build_parser
    from tests.test_cli import make_settings

    async def echo(websocket):
        await websocket.accept()
        await websocket.close()

    app = Starlette(routes=[WebSocketRoute("/v1/documents/ws", echo)])
    argv = ["serve", "--tls-cert", pki["server"][0], "--tls-key", pki["server"][1], "--tls-client-ca", pki["ca"], "--tls-client-san", ALLOWED, "--tls-ingest-san", INGEST]
    from citesearch.cli import _tls_options

    options = _tls_options(build_parser().parse_args(argv), make_settings())
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", **options))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started
    yield sock.getsockname()[1]
    server.should_exit = True
    thread.join(10)
    sock.close()


@pytest.mark.allow_network
def test_a_websocket_upgrade_is_judged_by_the_san_like_any_request(serve_ws, pki):
    # unlisted and wrong-group identities get the 403, and nobody gets 101: the app serves no WebSocket behind a SAN check
    assert "403" in _upgrade_status(pki, "other", serve_ws, "/v1/documents/ws")
    assert "403" in _upgrade_status(pki, "allowed", serve_ws, "/v1/documents/ws")
    assert "101" not in _upgrade_status(pki, "ingest", serve_ws, "/v1/documents/ws")
