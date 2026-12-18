"""OAuth 2.1 (Authorization Code + PKCE S256) for HTTP MCP servers against a local mock server."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import secrets
import socket
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import Mock

import pytest

from freehand import acp_mcp, cli, mcp, mcp_oauth, session, ui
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
        self.token_auth: list[str | None] = []
        self.redirects: dict[str, str] = {}
        self.paths: list[str] = []
        self.metadata: dict[str, Any] = {}
        self.resource_metadata: dict[str, Any] = {}
        self.refresh_error: int | None = None
        self.accept_refreshed = True
        self.deny_access = False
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
                srv.paths.append(path)
                if path in srv.redirects:
                    self._send(302, extra={"Location": srv.redirects[path]})
                    return
                base = srv.base_url
                if path in ("/prm", "/.well-known/oauth-protected-resource/mcp",
                            "/.well-known/oauth-protected-resource"):
                    prm: dict[str, Any] = {
                        "authorization_servers": [f"{base}/auth"],
                        "scopes_supported": ["mcp:read", "mcp:write"],
                    }
                    if srv.advertise_resource:
                        prm["resource"] = f"{base}/mcp"
                    self._json(200, {**prm, **srv.resource_metadata})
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
                    self._json(200, {**meta, **srv.metadata})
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
                srv.paths.append(path)
                if path in srv.redirects:
                    self._send(302, extra={"Location": srv.redirects[path]})
                    return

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
                    srv.token_auth.append(self.headers.get("Authorization"))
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
                        if form.get("resource") != srv.mcp_url or rec.get("resource") != srv.mcp_url:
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
                        if srv.refresh_error:
                            self._json(srv.refresh_error, {"error": "temporarily_unavailable"})
                            return
                        if srv.reject_refresh or rt not in srv.refresh_tokens:
                            self._json(400, {"error": "invalid_grant"})
                            return
                        srv.refresh_tokens.pop(rt)
                        srv.counter += 1
                        at = f"at-refreshed-{srv.counter}"
                        new_rt = f"rt-refreshed-{srv.counter}"
                        if srv.accept_refreshed:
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
                    if srv.deny_access:
                        self._json(403, {"rejected": auth_hdr})
                        return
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
                            "content": [{"type": "text", "text": "pong"}]}})
                    else:
                        self._json(200, {"jsonrpc": "2.0", "id": m["id"], "error": {
                            "code": -32601, "message": "unknown method"}})
                    return

                self._json(404, {"error": "not_found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.mcp_url = f"{self.base_url}/mcp"
        self.thread = threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()

    def login(self, **kwargs: Any) -> dict[str, Any]:
        return mcp_oauth.login(self.mcp_url, open_browser=_follow_browser, notify=lambda _: None, **kwargs)

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self) -> "MockOAuthMcpServer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _follow_browser(auth_url: str) -> None:
    """Simulate a user completing the OAuth consent redirect in a browser."""
    with urllib.request.urlopen(auth_url, timeout=5) as resp:
        resp.read()


def test_full_oauth_discovery_dcr_pkce_storage_and_tool_call(capsys, isolated_home):
    with MockOAuthMcpServer() as srv:
        rec = srv.login()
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
        assert capsys.readouterr().out == "pong\n"
        assert srv.seen_auth_headers[-3:] == [f"Bearer {rec['access_token']}"] * 3


def test_discovery_fallbacks_well_known_prm_and_oidc():
    with MockOAuthMcpServer(use_oidc_fallback=True, use_www_authenticate=False) as srv:
        meta = mcp_oauth.discover(srv.mcp_url)
        assert meta["authorization_endpoint"] == f"{srv.base_url}/oauth/authorize"
        assert meta["token_endpoint"] == f"{srv.base_url}/oauth/token"
        assert meta["resource"] == srv.mcp_url
        assert meta["scope"] == "mcp:read mcp:write"


def test_static_client_credentials_skip_dcr(monkeypatch):
    secret = secrets.token_urlsafe()
    monkeypatch.setenv("MCP_CLIENT_SECRET", secret)
    with MockOAuthMcpServer(enable_dcr=False) as srv:
        spec = {
            "url": srv.mcp_url,
            "oauth": {"client_id": "static-cid", "client_secret": "${MCP_CLIENT_SECRET}", "scope": "custom:scope"},
        }
        rec = srv.login(spec=spec)
        assert rec["client_id"] == "static-cid"
        assert srv.registered_clients == {}
        assert srv.token_requests[-1]["client_id"] == "static-cid"
        assert srv.token_requests[-1]["client_secret"] == secret
        assert rec["scope"] == "custom:scope"


def test_token_auto_refreshes_when_expired(capsys):
    with MockOAuthMcpServer(token_ttl=10) as srv:
        rec = srv.login()
        first_token = rec["access_token"]
        # Force expiry in auth.json so get_access_token must refresh before the MCP call.
        store = auth.Store()
        data = store.load()
        data["mcp_oauth"][mcp_oauth.normalize_server_url(srv.mcp_url)]["expires_at"] = time.time() - 5
        store.save(data)

        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
        capsys.readouterr()
        assert cli.main(["mcp", "call", "docs", "ping"]) == 0
        assert capsys.readouterr().out == "pong\n"
        fresh = mcp_oauth.get_record(srv.mcp_url)
        assert fresh["access_token"] != first_token and fresh["refresh_token"] != rec["refresh_token"]
        assert srv.seen_auth_headers[-3:] == [f"Bearer {fresh['access_token']}"] * 3
        assert len(srv.token_requests) == 2 and srv.token_requests[-1]["resource"] == srv.mcp_url


def test_token_refreshes_once_on_401_and_guides_login_when_still_unauthorized(capsys):
    with MockOAuthMcpServer() as srv:
        rec = srv.login()
        # Invalidate current access token on the server while keeping refresh token valid.
        srv.valid_tokens.discard(rec["access_token"])

        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
        capsys.readouterr()
        assert cli.main(["mcp", "call", "docs", "ping"]) == 0
        assert capsys.readouterr().out == "pong\n"
        assert len(srv.token_requests) == 2

        # Now invalidate both access token and refresh endpoint: must fail cleanly with login hint.
        srv.valid_tokens.clear()
        srv.reject_refresh = True
        assert cli.main(["mcp", "tools", "docs"]) == 1
        err = capsys.readouterr().err
        assert "HTTP 401" in err and "freehand mcp login docs" in err
        assert not mcp_oauth.has_token(srv.mcp_url)
        assert len(srv.token_requests) == 3


def test_explicit_authorization_header_takes_precedence_over_oauth_token(capsys, monkeypatch):
    with MockOAuthMcpServer() as srv:
        srv.login()
        explicit = secrets.token_urlsafe()
        srv.valid_tokens.add(explicit)
        monkeypatch.setenv("DOCS_AUTH", f"Bearer {explicit}")
        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url,
                         "--header", "authorization=${DOCS_AUTH}"]) == 0
        assert cli.main(["mcp"]) == 0
        assert "(signed in)" not in capsys.readouterr().out
        assert cli.main(["mcp", "call", "docs", "ping"]) == 0
        assert capsys.readouterr().out == "pong\n"
        assert srv.seen_auth_headers[-1] == f"Bearer {explicit}"
        srv.valid_tokens.discard(explicit)
        assert cli.main(["mcp", "tools", "docs"]) == 1
        assert "mcp login" not in capsys.readouterr().err
        assert len(srv.token_requests) == 1
        monkeypatch.delenv("DOCS_AUTH")
        assert cli.main(["mcp", "tools", "docs"]) == 0
        assert srv.seen_auth_headers[-1] != f"Bearer {explicit}"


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


def test_only_a_single_valid_loopback_callback_can_finish_login():
    with contextlib.closing(mcp_oauth._LoopbackCallback("expected")) as cb:
        for query in ("code=x", "code=x&state=wrong", "code=x&state=%C3%A9", "state=expected",
                      "state=expected&state=bad&code=x", "code=x&state=expected&code=y",
                      "code=x&state=expected&error=denied"):
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(f"{cb.redirect_uri}?{query}", timeout=5)
            assert err.value.code == 400
            err.value.close()
        url = f"{cb.redirect_uri}?state=expected&code=ok"
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(urllib.request.Request(url, headers={"Host": "other.example"}), timeout=5)
        assert err.value.code == 404
        err.value.close()
        assert not cb.done.is_set()
        with urllib.request.urlopen(url, timeout=5) as response:
            assert response.headers["Cache-Control"] == "no-store"
        assert cb.done.is_set() and cb.result["code"] == "ok"


def test_parse_www_authenticate_variants():
    assert mcp_oauth.parse_www_authenticate(
        'Bearer realm="mcp", resource_metadata="https://a.example/prm", scope="read write"'
    ) == {"realm": "mcp", "resource_metadata": "https://a.example/prm", "scope": "read write"}
    assert mcp_oauth.parse_www_authenticate(
        ['Basic realm="other"', 'Bearer resource_metadata="https://b.example/prm"']
    ) == {"resource_metadata": "https://b.example/prm"}
    assert mcp_oauth.parse_www_authenticate(None) == {}
    assert mcp_oauth.parse_www_authenticate(
        'Basic realm="example, Bearer scope=fake", bEaReR scope = "read write", realm="docs, inc.", Basic realm=x'
    ) == {"scope": "read write", "realm": "docs, inc."}
    with pytest.raises(mcp_oauth.OAuthError, match="duplicate"):
        mcp_oauth.parse_www_authenticate('Bearer scope="read", scope="write"')


def test_oauth_redirects_never_reach_another_origin():
    with MockOAuthMcpServer() as srv, MockOAuthMcpServer() as target:
        for path in ("/mcp", "/oauth/register", "/oauth/token"):
            srv.redirects = {path: target.mcp_url}
            with pytest.raises(mcp_oauth.OAuthError, match="HTTP 302"):
                srv.login()
            assert not mcp_oauth.has_token(srv.mcp_url)
        srv.redirects.clear()
        srv.login()
        srv.redirects["/mcp"] = target.mcp_url
        with pytest.raises(mcp.McpError, match="redirects are not followed"):
            mcp.Http({"url": srv.mcp_url}).send({"id": 1})
        srv.redirects["/oauth/revoke"] = target.mcp_url
        assert mcp_oauth.logout(srv.mcp_url)
        assert not mcp_oauth.has_token(srv.mcp_url)
        assert not target.paths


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


def test_session_servers_cannot_reuse_global_oauth_credentials(tmp_path):
    with MockOAuthMcpServer() as srv:
        srv.login()
        spec = acp_mcp.validate([{"name": "local", "type": "http", "url": srv.mcp_url, "headers": []}], tmp_path)
        with pytest.raises(mcp.McpError, match="HTTP 401") as err:
            mcp.Http(spec["local"]).send({"id": 1})
        assert "mcp login" not in str(err.value)
        assert srv.seen_auth_headers == [None, None]
        assert len(srv.token_requests) == 1


def test_web_tool_listing_uses_the_sign_in_without_exposing_credentials(tmp_path):
    from test_server import Client
    with MockOAuthMcpServer() as srv, contextlib.closing(Client(tmp_path)) as web:
        rec = srv.login()
        status, settings = web.request("/api/mcp", {"name": "docs", "url": srv.mcp_url})
        assert status == 200 and settings["mcp"] == [{"name": "docs", "target": srv.mcp_url, "kind": "url"}]
        assert rec["access_token"] not in json.dumps(settings) and rec["refresh_token"] not in json.dumps(settings)
        status, found = web.request("/api/mcp/docs/tools")
        assert status == 200 and found["tools"][0]["name"] == "ping"


def test_malformed_headers_cannot_enable_oauth_or_crash_listing():
    with MockOAuthMcpServer() as srv:
        srv.login()
        spec = {"url": srv.mcp_url, "headers": ["invalid"]}
        assert mcp.describe(spec, show_login=True) == srv.mcp_url
        with pytest.raises(mcp.McpError, match="HTTP headers"):
            mcp.Http(spec)


def test_sign_in_status_is_scoped_to_the_configured_endpoint(capsys):
    with MockOAuthMcpServer() as srv:
        srv.login()
        for other in (srv.mcp_url + "/", srv.mcp_url + "?other", srv.mcp_url + "#other", srv.base_url):
            assert not mcp_oauth.has_token(other)
        session.save_setting("mcp_servers", {"docs": {"url": srv.mcp_url}, "local": {"command": "echo"}})
        picker = Mock()
        picker.select.return_value = None
        ui.Interactive.mcp(picker)
        assert picker.select.call_args.args[1] == [("docs", srv.mcp_url + " (signed in)"), ("local", "echo")]
        assert cli.main(["mcp"]) == 0
        assert capsys.readouterr().out == f"docs  {srv.mcp_url} (signed in)\nlocal  echo\n"
        assert mcp_oauth.logout(srv.mcp_url)
        ui.Interactive.mcp(picker)
        assert picker.select.call_args.args[1][0] == ("docs", srv.mcp_url)


def test_no_automatic_browser_or_credential_file_on_anonymous_401(capsys, monkeypatch, isolated_home):
    with MockOAuthMcpServer() as srv:
        monkeypatch.setattr("webbrowser.open", lambda url: pytest.fail("unexpected sign-in"))
        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
        assert cli.main(["mcp", "tools", "docs"]) == 1
        assert "freehand mcp login docs" in capsys.readouterr().err
        assert srv.paths == ["/mcp"]
        assert not (isolated_home / "auth.json").exists()


def test_refresh_rotates_only_once_across_competing_calls():
    with MockOAuthMcpServer(token_ttl=10) as srv:
        original = srv.login()
        callers = threading.Barrier(6)

        def refresh():
            callers.wait(timeout=5)
            return mcp_oauth.refresh_access_token(srv.mcp_url, failed_token=original["access_token"])

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(refresh) for _ in range(6)]
            values = {future.result(timeout=10) for future in futures}
        updated = mcp_oauth.get_record(srv.mcp_url)
        assert values == {updated["access_token"]}
        assert updated["refresh_token"] != original["refresh_token"]
        assert len(srv.token_requests) == 2


def test_failed_refresh_does_not_discard_the_grant_or_send_anonymous_requests():
    with MockOAuthMcpServer() as srv:
        rec = srv.login()
        srv.valid_tokens.clear()
        srv.refresh_error = 503
        client = mcp.Http({"url": srv.mcp_url}, name="docs")
        with pytest.raises(mcp.McpError, match="token refresh failed .*503"):
            client.send({"id": 1})
        assert mcp_oauth.get_record(srv.mcp_url) == rec
        assert srv.seen_auth_headers == [None, f"Bearer {rec['access_token']}"]
        srv.refresh_error = None
        srv.accept_refreshed = False
        with pytest.raises(mcp.McpError, match="freehand mcp login docs"):
            client.send({"id": 1})
        assert len(srv.seen_auth_headers) == 4 and len(srv.token_requests) == 3


def test_non_401_errors_never_replay_a_call_or_echo_a_bearer_token(capsys):
    with MockOAuthMcpServer() as srv:
        rec = srv.login()
        srv.deny_access = True
        session.save_setting("mcp_servers", {"docs": {"url": srv.mcp_url}})
        assert cli.main(["mcp", "tools", "docs"]) == 1
        err = capsys.readouterr().err
        assert "HTTP 403" in err and rec["access_token"] not in err
        assert len(srv.token_requests) == 1 and len(srv.seen_auth_headers) == 2


def test_expired_grant_and_logout_leave_other_credentials_untouched():
    store = auth.Store()
    store.save({"accounts": {"another": {}}, "active": "another"})
    with MockOAuthMcpServer() as srv, MockOAuthMcpServer() as other:
        srv.login()
        other.login()
        data = store.load()
        data["mcp_oauth"][srv.mcp_url]["expires_at"] = time.time() - 1
        store.save(data)
        srv.reject_refresh = True
        with pytest.raises(mcp.McpError, match="expired.*freehand mcp login docs"):
            mcp.Http({"url": srv.mcp_url}, name="docs").send({"id": 1})
        assert srv.seen_auth_headers == [None] and not mcp_oauth.has_token(srv.mcp_url)
        assert mcp_oauth.logout(srv.mcp_url)
        assert mcp_oauth.has_token(other.mcp_url)
        assert store.load()["active"] == "another" and store.active() == {}


def test_no_early_expiry_without_a_refresh_token_and_no_loss_if_refresh_does_not_rotate():
    with MockOAuthMcpServer() as srv:
        rec = srv.login()
        old_refresh = rec["refresh_token"]
        mcp_oauth._apply_tokens(rec, {"access_token": secrets.token_urlsafe(), "expires_in": "10"})
        assert rec["refresh_token"] == old_refresh
        rec.pop("refresh_token")
        rec["refresh_at"] = time.time() - 10
        assert mcp_oauth._is_fresh(rec)
        rec["expires_at"] = time.time() - 1
        assert not mcp_oauth._is_fresh(rec)


@pytest.mark.parametrize("bad", [
    {"token_type": "DPoP"}, {"access_token": "bad\r\nheader"}, {"expires_in": True}, {"expires_in": -1},
    {"expires_in": "not a number"}, {"expires_in": "NaN"}, {"expires_in": "infinity"}, {"refresh_token": {}},
])
def test_an_invalid_token_response_cannot_replace_the_stored_grant(bad):
    record = {}
    with pytest.raises(mcp_oauth.OAuthError):
        mcp_oauth._apply_tokens(record, {"access_token": secrets.token_urlsafe(), **bad})
    assert not record


def test_only_the_expected_issuer_resource_and_explicit_s256_are_accepted():
    with MockOAuthMcpServer() as srv:
        srv.resource_metadata["resource"] = srv.base_url + "/other"
        with pytest.raises(mcp_oauth.OAuthError, match="resource"):
            srv.login()
        srv.resource_metadata.clear()
        srv.metadata["issuer"] = srv.base_url + "/other"
        with pytest.raises(mcp_oauth.OAuthError, match="issuer"):
            srv.login()
        srv.metadata.clear()
        for field in (None, [], "S256"):
            srv.metadata["code_challenge_methods_supported"] = field
            with pytest.raises(mcp_oauth.OAuthError, match="PKCE S256"):
                srv.login()
        assert not srv.registered_clients and not srv.token_requests


def test_resource_is_sent_even_when_omitted_from_metadata_and_scope_override_wins():
    with MockOAuthMcpServer(advertise_resource=False) as srv:
        rec = srv.login(scope="custom:read")
        assert rec["scope"] == "custom:read" and rec["resource"] == srv.mcp_url
        assert srv.token_requests[0]["resource"] == srv.mcp_url


def test_callback_issuer_is_checked_before_token_exchange():
    with MockOAuthMcpServer() as srv:
        srv.metadata["authorization_response_iss_parameter_supported"] = True
        with pytest.raises(mcp_oauth.OAuthError, match="issuer"):
            srv.login()
        assert not srv.token_requests


def test_static_client_basic_auth_covers_exchange_and_refresh(monkeypatch):
    with MockOAuthMcpServer(enable_dcr=False) as srv:
        srv.metadata["token_endpoint_auth_methods_supported"] = ["client_secret_basic"]
        secret = secrets.token_urlsafe()
        monkeypatch.setenv("MCP_SECRET", secret)
        spec = {"oauth": {"client_id": "client id", "client_secret": "${MCP_SECRET}"}}
        rec = srv.login(spec=spec)
        assert mcp_oauth.refresh_access_token(srv.mcp_url, spec=spec, failed_token=rec["access_token"])
        expected = base64.b64encode(f"client+id:{secret}".encode()).decode()
        assert srv.token_auth == ["Basic " + expected] * 2
        assert all("client_secret" not in form for form in srv.token_requests)


def test_reject_ambiguous_urls_and_remote_loopback_metadata():
    for url in ("https://user@example.com", "https://[::1", "https://example.com:65536", "https://host:bad",
                "https://host/#part", "https://host/\npath", "http://127.0.0.1:0", "http://[::1]other/mcp"):
        with pytest.raises(mcp_oauth.OAuthError):
            mcp_oauth.validate_url(url)
    assert mcp_oauth.validate_url("http://[::1]/mcp") == "http://[::1]/mcp"
    with pytest.raises(mcp_oauth.OAuthError, match="loopback"):
        mcp_oauth.discover("https://mcp.example", {"resource_metadata": "http://localhost/meta"})


def test_invalid_callback_ports_and_unreadable_store_report_clean_cli_errors(capsys, isolated_home):
    with MockOAuthMcpServer() as srv:
        assert cli.main(["mcp", "add", "docs", "--url", srv.mcp_url]) == 0
        for port in ("-1", "65536"):
            assert cli.main(["mcp", "login", "docs", "--port", port]) == 1
            assert "callback port" in capsys.readouterr().err
        assert not srv.paths
        path = isolated_home / "auth.json"
        path.write_text("[]")
        assert cli.main(["mcp", "logout", "docs"]) == 1
        assert "auth.json" in capsys.readouterr().err and path.read_text() == "[]"
