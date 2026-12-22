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
    for name, uri in (("allowed", ALLOWED), ("other", OTHER)):
        files[name] = _write(tmp_path, name, *_issue(name, ca.subject, ca_key, [x509.UniformResourceIdentifier(uri)]))
    files["nosan"] = _write(tmp_path, "nosan", *_issue("nosan", ca.subject, ca_key, []))
    return files


@pytest.fixture
def serve(pki):
    """A real TLS server on an ephemeral loopback port, requiring a client certificate and checking the URI SAN."""
    import socket

    async def probe(request):
        return JSONResponse({"ok": True})

    app = Starlette(routes=[Route("/healthz", probe), Route("/v1/ground", probe, methods=["POST"])])
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    certfile, keyfile = pki["server"]
    config = uvicorn.Config(
        app, ssl_certfile=certfile, ssl_keyfile=keyfile, ssl_ca_certs=pki["ca"], ssl_cert_reqs=ssl.CERT_REQUIRED,
        http=san_protocol(frozenset({ALLOWED})), log_level="warning",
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
