"""OAuth 2.1 (Authorization Code + PKCE S256) for HTTP MCP servers against a local mock server."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from freehand import cli, mcp, mcp_oauth, session
from freehand.runtime import auth


class MockOAuthMcpServer:
    """Real local HTTP server implementing MCP streamable HTTP + RFC 9728 + RFC 8414 + RFC 7591 + PKCE S256."""

    def __init__(self, *, use_oidc_fallback: bool = False, advertise_resource: bool = True,
                 enable_dcr: bool = True, use_www_authenticate: bool = True,
                 token_ttl: int = 3600, reject_refresh: bool = False,
                 bad_endpoint_url: str | None = None, s256_supported: bool = True) -> None:
        self.use_oidc_fallback = use_oidc_fallback
        self.advertise_resource = advertise_resource
        self.enable_dcr = enable_dcr
        self.use_www_authenticate = use_www_authenticate
        self.token_ttl = token_ttl
        self.reject_refresh = reject_refresh
        self.bad_endpoint_url = bad_endpoint_url
        self.s256_supported = s256_supported

        self.registered_clients: dict[str, dict[str, Any]] = {}
        self.codes: dict[str, dict[str, Any]] = {}
        self.valid_tokens: set[str] = set()
        self.refresh_tokens: dict[str, str] = {}
        self.revoked_tokens: list[str] = []
        self.seen_auth_headers: list[str | None] = []
        self.token_requests: list[dict[str, str]] = []
        self.counter = 0

        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _send(self, status: int, body: bytes = b"", kind: str = "application/json",
                      extra: dict[str, str] | None = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _json(self, status: int, data: dict[str, Any], extra: dict[str, str] | None = None) -> None:
                self._send(status, json.dumps(data).encode("utf-8"), extra=extra)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path
                base = srv.base_url
                if path in ("/prm", "/.well-known/oauth-protected-resource/mcp",
                            "/.well-known/oauth-protected-resource"):
                    prm: dict[str, Any] = {
                        "authorization_servers": [f"{base}/auth"],
                        "scopes_supported": ["mcp:read", "mcp:write"],
                    }
                    if srv.advertise_resource:
                        prm["resource"] = f"{base}/mcp"
                    self._json(200, prm)
                    return

                as_paths = ["/.well-known/openid-configuration/auth", "/auth/.well-known/openid-configuration"] \
                    if srv.use_oidc_fallback else ["/.well-known/oauth-authorization-server/auth"]
                if path in as_paths:
                    meta: dict[str, Any] = {
                        "issuer": f"{base}/auth",
                        "authorization_endpoint": srv.bad_endpoint_url or f"{base}/oauth/authorize",
                        "token_endpoint": f"{base}/oauth/token",
                        "revocation_endpoint": f"{base}/oauth/revoke",
                        "code_challenge_methods_supported": ["S256"] if srv.s256_supported else ["plain"],
                    }
                    if srv.enable_dcr:
                        meta["registration_endpoint"] = f"{base}/oauth/register"
                    self._json(200, meta)
                    return

                if path == "/oauth/authorize":
                    q = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
                    srv.counter += 1
                    code = f"code-{srv.counter}"
                    srv.codes[code] = q
                    redir = q["redirect_uri"]
                    sep = "&" if "?" in redir else "?"
                    loc = f"{redir}{sep}{urllib.parse.urlencode({'code': code, 'state': q.get('state', '')})}"
                    self._send(302, b"", extra={"Location": loc})
                    return

                self._json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)

                if path == "/oauth/register":
                    if not srv.enable_dcr:
                        self._json(404, {"error": "not_found"})
                        return
                    body = json.loads(raw.decode("utf-8"))
                    srv.counter += 1
                    cid = f"dcr-client-{srv.counter}"
                    srv.registered_clients[cid] = body
                    self._json(201, {
                        "client_id": cid,
                        "redirect_uris": body.get("redirect_uris") or [],
                        "token_endpoint_auth_method": "none",
                    })
                    return

                if path == "/oauth/token":
                    form = {k: v[0] for k, v in urllib.parse.parse_qs(raw.decode("utf-8")).items()}
                    srv.token_requests.append(form)
                    grant = form.get("grant_type")
                    if grant == "authorization_code":
                        rec = srv.codes.pop(form.get("code", ""), None)
                        if not rec:
                            self._json(400, {"error": "invalid_grant"})
                            return
                        verifier = form.get("code_verifier", "")
                        expected = base64.urlsafe_b64encode(
                            hashlib.sha256(verifier.encode("ascii")).digest()
                        ).rstrip(b"=").decode("ascii")
                        if expected != rec.get("code_challenge") or rec.get("code_challenge_method") != "S256":
                            self._json(400, {"error": "invalid_grant", "error_description": "pkce failed"})
                            return
                        if form.get("redirect_uri") != rec.get("redirect_uri"):
                            self._json(400, {"error": "invalid_grant", "error_description": "redirect mismatch"})
                            return
                        if srv.advertise_resource and form.get("resource") != f"{srv.base_url}/mcp":
                            self._json(400, {"error": "invalid_target"})
                            return
                        srv.counter += 1
                        at = f"at-{srv.counter}"
                        rt = f"rt-{srv.counter}"
                        srv.valid_tokens.add(at)
                        srv.refresh_tokens[rt] = form.get("client_id", "")
                        self._json(200, {
                            "access_token": at, "token_type": "Bearer",
                            "expires_in": srv.token_ttl, "refresh_token": rt,
                            "scope": rec.get("scope", ""),
                        })
                        return
                    if grant == "refresh_token":
                        rt = form.get("refresh_token", "")
                        if srv.reject_refresh or rt not in srv.refresh_tokens:
                            self._json(400, {"error": "invalid_grant"})
                            return
                        srv.refresh_tokens.pop(rt)
                        srv.counter += 1
                        at = f"at-refreshed-{srv.counter}"
                        new_rt = f"rt-refreshed-{srv.counter}"
                        srv.valid_tokens.add(at)
                        srv.refresh_tokens[new_rt] = form.get("client_id", "")
                        self._json(200, {
                            "access_token": at, "token_type": "Bearer",
                            "expires_in": srv.token_ttl, "refresh_token": new_rt,
                        })
                        return
                    self._json(400, {"error": "unsupported_grant_type"})
                    return

                if path == "/oauth/revoke":
                    form = {k: v[0] for k, v in urllib.parse.parse_qs(raw.decode("utf-8")).items()}
                    if form.get("token"):
                        srv.revoked_tokens.append(form["token"])
                    self._send(200, b"")
                    return

                if path == "/mcp":
                    auth_hdr = self.headers.get("Authorization")
                    srv.seen_auth_headers.append(auth_hdr)
                    token = auth_hdr[7:] if auth_hdr and auth_hdr.startswith("Bearer ") else None
                    if token not in srv.valid_tokens:
                        extra = {}
                        if srv.use_www_authenticate:
                            extra["WWW-Authenticate"] = (
                                f'Bearer resource_metadata="{srv.base_url}/prm", scope="mcp:read"'
                            )
                        self._json(401, {"error": "unauthorized"}, extra=extra)
                        return
                    m = json.loads(raw.decode("utf-8"))
                    method = m.get("method")
                    if method == "initialize":
                        self._json(200, {"jsonrpc": "2.0", "id": m["id"], "result": {
                            "protocolVersion": "2025-06-18", "capabilities": {}}},
                            extra={"Mcp-Session-Id": "sess-1"})
                    elif "id" not in m:
                        self._send(202, b"")
                    elif method == "tools/list":
                        self._json(200, {"jsonrpc": "2.0", "id": m["id"], "result": {
                            "tools": [{"name": "ping", "description": "Ping the server."}]}})
                    elif method == "tools/call":
                        self._json(200, {"jsonrpc": "2.0", "id": m["id"], "result": {
                            "content": [{"type": "text", "text": f"pong:{token}"}]}})
                    else:
                        self._json(200, {"jsonrpc": "2.0", "id": m["id"], "error": {
                            "code": -32601, "message": "unknown method"}})
                    return

                self._json(404, {"error": "not_found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.mcp_url = f"{self.base_url}/mcp"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self) -> "MockOAuthMcpServer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _follow_browser(auth_url: str) -> None:
    """Simulate a user completing the OAuth consent redirect in a browser."""
    def _run() -> None:
        with urllib.request.urlopen(auth_url, timeout=10) as resp:
            resp.read()
    threading.Thread(target=_run, daemon=True).start()


def test_full_oauth_discovery_dcr_pkce_storage_and_tool_call(capsys, isolated_home):
    with MockOAuthMcpServer() as srv:
        rec = mcp_oauth.login(srv.mcp_url, open_browser=_follow_browser, notify=lambda _: None)
        assert rec["client_id"].startswith("dcr-client-")
        assert rec["access_token"].startswith("at-")
        assert rec["refresh_token"].startswith("rt-")
        assert rec["resource"] == srv.mcp_url
        assert len(srv.registered_clients) == 1
        assert srv.token_requests[-1]["resource"] == srv.mcp_url

        auth_path = isolated_home / "auth.json"
        assert auth_path.exists()
        mode = stat.S_IMODE(os.stat(auth_path).st_mode)
        assert mode == 0o600
        saved = json.loads(auth_path.read_text(encoding="utf-8"))
        key = mcp_oauth.normalize_server_url(srv.mcp_url)
        assert key in saved["mcp_oauth"]

        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
        capsys.readouterr()
        assert rec["access_token"] not in json.dumps(session.load_settings())

        assert cli.main(["mcp"]) == 0
        assert "(signed in)" in capsys.readouterr().out

        assert cli.main(["mcp", "tools", "docs"]) == 0
        assert capsys.readouterr().out == "ping  Ping the server.\n"
        assert cli.main(["mcp", "call", "docs", "ping"]) == 0
        assert capsys.readouterr().out == f"pong:{rec['access_token']}\n"


def test_discovery_fallbacks_well_known_prm_and_oidc():
    with MockOAuthMcpServer(use_oidc_fallback=True, use_www_authenticate=False) as srv:
        meta = mcp_oauth.discover(srv.mcp_url)
        assert meta["authorization_endpoint"] == f"{srv.base_url}/oauth/authorize"
        assert meta["token_endpoint"] == f"{srv.base_url}/oauth/token"
        assert meta["resource"] == srv.mcp_url
        assert meta["scope"] == "mcp:read mcp:write"


def test_static_client_credentials_skip_dcr(monkeypatch):
    monkeypatch.setenv("MCP_CLIENT_SECRET", "top-secret")
    with MockOAuthMcpServer(enable_dcr=False) as srv:
        spec = {
            "url": srv.mcp_url,
            "oauth": {"client_id": "static-cid", "client_secret": "${MCP_CLIENT_SECRET}", "scope": "custom:scope"},
        }
        rec = mcp_oauth.login(srv.mcp_url, spec=spec, open_browser=_follow_browser, notify=lambda _: None)
        assert rec["client_id"] == "static-cid"
        assert srv.registered_clients == {}
        assert srv.token_requests[-1]["client_id"] == "static-cid"
        assert srv.token_requests[-1]["client_secret"] == "top-secret"


def test_token_auto_refreshes_when_expired(capsys):
    with MockOAuthMcpServer(token_ttl=10) as srv:
        rec = mcp_oauth.login(srv.mcp_url, open_browser=_follow_browser, notify=lambda _: None)
        first_token = rec["access_token"]
        # Force expiry in auth.json so get_access_token must refresh before the MCP call.
        store = auth.Store()
        data = store.load()
        data["mcp_oauth"][mcp_oauth.normalize_server_url(srv.mcp_url)]["expires_at"] = time.time() - 5
        store.save(data)

        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
        capsys.readouterr()
        assert cli.main(["mcp", "call", "docs", "ping"]) == 0
        out = capsys.readouterr().out.strip()
        assert out.startswith("pong:at-refreshed-") and out != f"pong:{first_token}"


def test_token_refreshes_once_on_401_and_guides_login_when_still_unauthorized(capsys):
    with MockOAuthMcpServer() as srv:
        rec = mcp_oauth.login(srv.mcp_url, open_browser=_follow_browser, notify=lambda _: None)
        # Invalidate current access token on the server while keeping refresh token valid.
        srv.valid_tokens.discard(rec["access_token"])

        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
        capsys.readouterr()
        assert cli.main(["mcp", "call", "docs", "ping"]) == 0
        assert capsys.readouterr().out.strip().startswith("pong:at-refreshed-")

        # Now invalidate both access token and refresh endpoint: must fail cleanly with login hint.
        srv.valid_tokens.clear()
        srv.reject_refresh = True
        assert cli.main(["mcp", "tools", "docs"]) == 1
        err = capsys.readouterr().err
        assert "HTTP 401" in err and "freehand mcp login docs" in err


def test_explicit_authorization_header_takes_precedence_over_oauth_token(capsys):
    with MockOAuthMcpServer() as srv:
        mcp_oauth.login(srv.mcp_url, open_browser=_follow_browser, notify=lambda _: None)
        srv.valid_tokens.add("explicit-tok")
        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url,
                         "--header", "Authorization=Bearer explicit-tok"]) == 0
        capsys.readouterr()
        assert cli.main(["mcp", "call", "docs", "ping"]) == 0
        assert capsys.readouterr().out.strip() == "pong:explicit-tok"


def test_cli_login_and_logout_flow(capsys, monkeypatch):
    with MockOAuthMcpServer() as srv:
        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
        assert cli.main(["mcp", "add", "local", "--", "echo", "hi"]) == 0
        capsys.readouterr()

        # Login/logout on a stdio server is rejected with exit code 2.
        assert cli.main(["mcp", "login", "local"]) == 2
        assert "not an HTTP server" in capsys.readouterr().err
        assert cli.main(["mcp", "logout", "local"]) == 2
        capsys.readouterr()

        import webbrowser
        monkeypatch.setattr(webbrowser, "open", _follow_browser)
        assert cli.main(["mcp", "login", "docs"]) == 0
        assert "Signed in to docs." in capsys.readouterr().out
        assert mcp_oauth.has_token(srv.mcp_url)

        assert cli.main(["mcp", "logout", "docs"]) == 0
        assert "Signed out of docs." in capsys.readouterr().out
        assert not mcp_oauth.has_token(srv.mcp_url)
        assert len(srv.revoked_tokens) == 1

        # Second logout is a clean no-op.
        assert cli.main(["mcp", "logout", "docs"]) == 0
        assert "Not signed in to docs." in capsys.readouterr().out


def test_security_rejects_non_https_remote_urls():
    for bad in ("http://example.com/mcp", "http://10.0.0.1/token", "ftp://example.com/x"):
        with pytest.raises(mcp_oauth.OAuthError, match="non-HTTPS"):
            mcp_oauth.validate_url(bad)
    for invalid in ("javascript:alert(1)", "file:///etc/passwd", ""):
        with pytest.raises(mcp_oauth.OAuthError):
            mcp_oauth.validate_url(invalid)
    for good in ("https://example.com/mcp", "http://127.0.0.1:8080/mcp", "http://localhost:3000/mcp"):
        assert mcp_oauth.validate_url(good) == good

    with MockOAuthMcpServer(bad_endpoint_url="http://evil.example.com/authorize") as srv:
        with pytest.raises(mcp_oauth.OAuthError, match="non-HTTPS"):
            mcp_oauth.discover(srv.mcp_url)

    with MockOAuthMcpServer(s256_supported=False) as srv:
        with pytest.raises(mcp_oauth.OAuthError, match="PKCE S256"):
            mcp_oauth.discover(srv.mcp_url)


def test_security_rejects_state_mismatch_on_callback():
    with MockOAuthMcpServer() as srv:
        mismatch_status: list[int] = []

        def _attack_then_complete(auth_url: str) -> None:
            def _run() -> None:
                q = urllib.parse.parse_qs(urllib.parse.urlsplit(auth_url).query)
                redir = q["redirect_uri"][0]
                forged = f"{redir}?code=forged-code&state=wrong-state"
                try:
                    urllib.request.urlopen(forged, timeout=5)
                except urllib.error.HTTPError as exc:
                    mismatch_status.append(exc.code)
                # Legitimate callback still succeeds after the forged one was rejected.
                with urllib.request.urlopen(auth_url, timeout=10) as resp:
                    resp.read()
            threading.Thread(target=_run, daemon=True).start()

        rec = mcp_oauth.login(srv.mcp_url, open_browser=_attack_then_complete, notify=lambda _: None)
        assert mismatch_status == [400]
        assert rec["access_token"].startswith("at-")


def test_parse_www_authenticate_variants():
    assert mcp_oauth.parse_www_authenticate(
        'Bearer realm="mcp", resource_metadata="https://a.example/prm", scope="read write"'
    ) == {"realm": "mcp", "resource_metadata": "https://a.example/prm", "scope": "read write"}
    assert mcp_oauth.parse_www_authenticate(
        ['Basic realm="other"', 'Bearer resource_metadata="https://b.example/prm"']
    ) == {"resource_metadata": "https://b.example/prm"}
    assert mcp_oauth.parse_www_authenticate(None) == {}


def test_http_redirect_never_reaches_another_origin():
    target_seen: list[str | None] = []

    class TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            target_seen.append(self.headers.get("Authorization"))
            body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    target_srv = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    threading.Thread(target=target_srv.serve_forever, daemon=True).start()
    redirect_to = [f"http://127.0.0.1:{target_srv.server_address[1]}/mcp"]

    class RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_POST(self) -> None:
            self.send_response(302)
            self.send_header("Location", redirect_to[0])
            self.send_header("Content-Length", "0")
            self.end_headers()

    redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
    try:
        origin_url = f"http://127.0.0.1:{redir_srv.server_address[1]}/mcp"
        transport = mcp.Http({"url": origin_url, "headers": {"Authorization": "Bearer secret-tok"}}, name="docs")
        with pytest.raises(mcp.McpError, match="redirects are not followed"):
            transport.send({"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert target_seen == []

        redirect_to[0] = "http://evil.example.com/mcp"
        with pytest.raises(mcp.McpError, match="redirects are not followed"):
            transport.send({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        target_srv.shutdown()
        target_srv.server_close()


def test_busy_callback_port_raises_oauth_error_and_cli_exits_cleanly(capsys):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        busy_port = busy.getsockname()[1]

        with pytest.raises(mcp_oauth.OAuthError, match=f"127.0.0.1:{busy_port}"):
            mcp_oauth._LoopbackCallback("state-1", port=busy_port)

        with MockOAuthMcpServer() as srv:
            assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
            capsys.readouterr()
            assert cli.main(["mcp", "login", "docs", "--port", str(busy_port), "--no-open"]) == 1
            assert f"127.0.0.1:{busy_port}" in capsys.readouterr().err


def test_callback_ignores_duplicate_requests_after_first_completion():
    cb = mcp_oauth._LoopbackCallback("state-ok", port=0)
    try:
        with urllib.request.urlopen(f"{cb.redirect_uri}?code=first-code&state=state-ok", timeout=5) as r1:
            assert r1.status == 200
        with urllib.request.urlopen(f"{cb.redirect_uri}?code=second-code&state=state-ok", timeout=5) as r2:
            assert r2.status == 200
        with urllib.request.urlopen(f"{cb.redirect_uri}?error=access_denied&state=state-ok", timeout=5) as r3:
            assert r3.status == 200
        assert cb.result == {"code": "first-code", "state": "state-ok"}
    finally:
        cb.close()


def test_basic_auth_percent_encodes_client_credentials():
    headers, fields = mcp_oauth._token_auth_headers_and_fields("id:a/b", "sec+c=d", "client_secret_basic")
    assert fields == {}
    decoded = base64.b64decode(headers["Authorization"].split(" ", 1)[1]).decode("ascii")
    assert decoded == "id%3Aa%2Fb:sec%2Bc%3Dd"
