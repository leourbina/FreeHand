"""OAuth 2.1 (Authorization Code + PKCE S256) for HTTP MCP servers.

Implements RFC 9728 Protected Resource Metadata discovery, RFC 8414 / OIDC Authorization Server Metadata discovery,
RFC 7591 Dynamic Client Registration, RFC 8707 resource indicators, loopback redirect callback on 127.0.0.1, and
token storage/refresh in $FREEHAND_HOME/auth.json (mode 0600) under the "mcp_oauth" key. Standard library only.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from freehand import __version__
from freehand.runtime import auth

CALLBACK_PATH = "/callback"
REFRESH_MARGIN_S = 60
DEFAULT_TIMEOUT_S = 30.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
TERMINAL_REFRESH_ERRORS = {
    "invalid_grant", "invalid_token", "invalid_client", "unauthorized_client",
    "invalid_refresh_token", "refresh_token_expired", "refresh_token_invalidated", "refresh_token_reused",
}

_AUTH_PARAM_RE = re.compile(r'([A-Za-z0-9_!#$%&\'*+.^`|~-]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s,]+))')


class OAuthError(Exception):
    """What went wrong during MCP OAuth discovery, sign-in, or token refresh."""


def validate_url(url: str, label: str = "URL") -> str:
    """Ensure *url* uses https://, or http:// on a loopback address only."""
    if not isinstance(url, str) or not url.strip():
        raise OAuthError(f"missing {label}")
    parsed = urllib.parse.urlsplit(url.strip())
    host = (parsed.hostname or "").lower()
    if not host:
        raise OAuthError(f"invalid {label}: {url!r}")
    if parsed.scheme == "https":
        return url.strip()
    if parsed.scheme == "http" and host in LOOPBACK_HOSTS:
        return url.strip()
    raise OAuthError(f"refusing non-HTTPS {label}: {url!r} (only https:// or loopback http:// is allowed)")


def normalize_server_url(url: str) -> str:
    """Canonical key for storing an HTTP MCP server's OAuth state in auth.json."""
    parsed = urllib.parse.urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parsed.port
    default_port = 443 if scheme == "https" else 80 if scheme == "http" else None
    netloc = f"{host}:{port}" if port and port != default_port else host
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, netloc, path, parsed.query, ""))


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        validate_url(newurl, "redirect URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SafeRedirectHandler)


def _urlopen(req: urllib.request.Request, timeout: float = DEFAULT_TIMEOUT_S) -> Any:
    validate_url(req.full_url, "endpoint URL")
    return _OPENER.open(req, timeout=timeout)


def _get_json(url: str, timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    validate_url(url, "metadata URL")
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": f"freehand/{__version__}"})
    with _urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    data = json.loads(raw.decode("utf-8", "replace")) if raw.strip() else {}
    if not isinstance(data, dict):
        raise OAuthError(f"expected JSON object from {url}")
    return data


def _post_json(url: str, payload: dict[str, Any], timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    validate_url(url, "endpoint URL")
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"freehand/{__version__}",
        },
    )
    with _urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    data = json.loads(raw.decode("utf-8", "replace")) if raw.strip() else {}
    if not isinstance(data, dict):
        raise OAuthError(f"expected JSON object from {url}")
    return data


def _post_form(url: str, fields: dict[str, str], headers: dict[str, str] | None = None,
               timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    validate_url(url, "token endpoint")
    req_headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "User-Agent": f"freehand/{__version__}",
        **(headers or {}),
    }
    req = urllib.request.Request(url, data=urllib.parse.urlencode(fields).encode("ascii"),
                                 method="POST", headers=req_headers)
    with _urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    data = json.loads(raw.decode("utf-8", "replace")) if raw.strip() else {}
    if not isinstance(data, dict):
        raise OAuthError(f"expected JSON object from {url}")
    return data


def parse_www_authenticate(header_values: list[str] | str | None) -> dict[str, str]:
    """Extract Bearer challenge parameters from WWW-Authenticate header(s)."""
    if not header_values:
        return {}
    values = [header_values] if isinstance(header_values, str) else list(header_values)
    for raw in values:
        m = re.search(r"(?:^|,\s*)Bearer\s+(.*)$", raw, flags=re.IGNORECASE)
        if not m:
            continue
        rest = m.group(1)
        params: dict[str, str] = {}
        pos = 0
        while pos < len(rest):
            while pos < len(rest) and rest[pos] in " \t,":
                pos += 1
            if pos >= len(rest):
                break
            pm = _AUTH_PARAM_RE.match(rest, pos)
            if not pm:
                break
            key = pm.group(1).lower()
            val = re.sub(r"\\(.)", r"\1", pm.group(2)) if pm.group(2) is not None else pm.group(3)
            params[key] = val
            pos = pm.end()
        if params:
            return params
    return {}


def _probe_www_authenticate(server_url: str, timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, str]:
    """Send an unauthenticated MCP initialize probe to read a 401 WWW-Authenticate header if present."""
    validate_url(server_url, "server URL")
    payload = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "freehand", "version": __version__}},
    }).encode("utf-8")
    req = urllib.request.Request(
        server_url, data=payload, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                 "User-Agent": f"freehand/{__version__}"},
    )
    try:
        with _urlopen(req, timeout=timeout):
            return {}
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            return parse_www_authenticate(exc.headers.get_all("WWW-Authenticate"))
        return {}
    except (urllib.error.URLError, TimeoutError, OSError):
        return {}


def _origin(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


def _prm_candidates(server_url: str, advertised: str | None) -> list[str]:
    urls: list[str] = []
    if advertised:
        urls.append(validate_url(advertised, "resource_metadata URL"))
    parsed = urllib.parse.urlsplit(server_url)
    origin = _origin(server_url)
    path = parsed.path.rstrip("/")
    if path:
        urls.append(f"{origin}/.well-known/oauth-protected-resource{path}")
    urls.append(f"{origin}/.well-known/oauth-protected-resource")
    return list(dict.fromkeys(urls))


def _as_metadata_candidates(issuer_url: str) -> list[str]:
    parsed = urllib.parse.urlsplit(issuer_url)
    origin = _origin(issuer_url)
    path = parsed.path.rstrip("/")
    if path:
        return [
            f"{origin}/.well-known/oauth-authorization-server{path}",
            f"{origin}/.well-known/openid-configuration{path}",
            f"{origin}{path}/.well-known/openid-configuration",
        ]
    return [
        f"{origin}/.well-known/oauth-authorization-server",
        f"{origin}/.well-known/openid-configuration",
    ]


def discover(server_url: str, www_authenticate: dict[str, str] | None = None,
             timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """Discover OAuth 2.1 metadata for *server_url* via RFC 9728, RFC 8414, and OIDC well-known fallbacks."""
    validate_url(server_url, "server URL")
    challenge = www_authenticate if www_authenticate is not None else _probe_www_authenticate(server_url, timeout)

    prm: dict[str, Any] = {}
    for candidate in _prm_candidates(server_url, challenge.get("resource_metadata")):
        try:
            data = _get_json(candidate, timeout=timeout)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue
        if data.get("authorization_servers") or data.get("resource"):
            prm = data
            break

    auth_servers = prm.get("authorization_servers")
    if isinstance(auth_servers, list) and auth_servers and isinstance(auth_servers[0], str):
        issuer_url = validate_url(auth_servers[0], "authorization_server URL")
    else:
        issuer_url = _origin(server_url)

    as_meta: dict[str, Any] = {}
    for candidate in _as_metadata_candidates(issuer_url):
        try:
            data = _get_json(candidate, timeout=timeout)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue
        if data.get("authorization_endpoint") and data.get("token_endpoint"):
            as_meta = data
            break
    if not as_meta:
        raise OAuthError(f"could not discover OAuth metadata for {server_url}")

    auth_ep = validate_url(str(as_meta["authorization_endpoint"]), "authorization_endpoint")
    token_ep = validate_url(str(as_meta["token_endpoint"]), "token_endpoint")
    reg_ep = validate_url(str(as_meta["registration_endpoint"]), "registration_endpoint") \
        if as_meta.get("registration_endpoint") else None
    rev_ep = validate_url(str(as_meta["revocation_endpoint"]), "revocation_endpoint") \
        if as_meta.get("revocation_endpoint") else None

    methods = as_meta.get("code_challenge_methods_supported")
    if isinstance(methods, list) and methods and "S256" not in methods:
        raise OAuthError("authorization server does not support PKCE S256")

    resource = validate_url(str(prm["resource"]), "resource") if prm.get("resource") else None
    scope = challenge.get("scope") or ""
    if not scope and isinstance(prm.get("scopes_supported"), list):
        scope = " ".join(str(s) for s in prm["scopes_supported"] if isinstance(s, str) and s.strip())

    return {
        "issuer": str(as_meta.get("issuer") or issuer_url),
        "authorization_endpoint": auth_ep,
        "token_endpoint": token_ep,
        "registration_endpoint": reg_ep,
        "revocation_endpoint": rev_ep,
        "resource": resource,
        "scope": scope,
    }


def register_client(registration_endpoint: str, redirect_uri: str,
                    timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """Dynamic Client Registration (RFC 7591) for a public native loopback client."""
    payload = {
        "client_name": "Freehand",
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }
    try:
        data = _post_json(registration_endpoint, payload, timeout=timeout)
    except urllib.error.HTTPError as exc:
        code = auth.error_code(exc.read().decode("utf-8", "replace"))
        raise OAuthError(f"dynamic client registration failed (HTTP {exc.code}, {code or 'no error code'})") from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise OAuthError(f"dynamic client registration failed ({exc})") from None
    if not data.get("client_id"):
        raise OAuthError("dynamic client registration response is missing client_id")
    return data


class _LoopbackCallback:
    """Loopback listener on 127.0.0.1 for the OAuth 2.1 browser redirect."""

    def __init__(self, state: str, port: int = 0) -> None:
        self.state = state
        self.result: dict[str, str] = {}
        self.state_mismatches = 0
        self._lock = threading.Lock()
        self.done = threading.Event()
        cb = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _page(self, status: int, text: str) -> None:
                safe = html.escape(text)
                body = (f"<!doctype html><meta charset=utf-8><title>Freehand MCP</title>"
                        f"<body style='font-family:system-ui;padding:3em'><p>{safe}</p></body>").encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path != CALLBACK_PATH:
                    self._page(404, "Not found.")
                    return
                with cb._lock:
                    if cb.done.is_set():
                        self._page(200, "Sign-in already completed. You can close this window.")
                        return
                    q = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
                    if not secrets.compare_digest(q.get("state") or "", cb.state):
                        cb.state_mismatches += 1
                        self._page(400, "State mismatch: this callback does not match the pending sign-in.")
                        return
                    if q.get("error"):
                        status, msg = 400, "Sign-in was not completed. You can close this window."
                    elif not q.get("code"):
                        status, msg = 400, "The callback did not contain an authorization code."
                        q = {"error": "missing_code"}
                    else:
                        status = 200
                        msg = "Signed in to MCP server. You can close this window and return to the terminal."
                    cb.result = q
                    cb.done.set()
                self._page(status, msg)

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError as exc:
            raise OAuthError(f"could not listen on 127.0.0.1:{port} ({exc.strerror or exc})") from None
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self.port}{CALLBACK_PATH}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _expand(value: Any) -> str:
    import os
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: os.environ.get(m.group(1), ""), str(value))


def _static_client(spec: dict[str, Any] | None) -> tuple[str | None, str | None, str | None]:
    """Optional static client_id, client_secret, and scope from server config."""
    if not isinstance(spec, dict):
        return None, None, None
    oauth_cfg = spec.get("oauth") if isinstance(spec.get("oauth"), dict) else {}
    cid = oauth_cfg.get("client_id") or spec.get("client_id")
    csec = oauth_cfg.get("client_secret") or spec.get("client_secret")
    scope = oauth_cfg.get("scope") or spec.get("scope")
    return (
        _expand(cid).strip() or None if cid else None,
        _expand(csec).strip() or None if csec else None,
        _expand(scope).strip() or None if scope else None,
    )


def _token_auth_headers_and_fields(client_id: str, client_secret: str | None,
                                   auth_method: str | None) -> tuple[dict[str, str], dict[str, str]]:
    if client_secret and auth_method == "client_secret_basic":
        enc_id = urllib.parse.quote(client_id, safe="")
        enc_sec = urllib.parse.quote(client_secret, safe="")
        raw = base64.b64encode(f"{enc_id}:{enc_sec}".encode("utf-8")).decode("ascii")
        return {"Authorization": f"Basic {raw}"}, {}
    fields = {"client_id": client_id}
    if client_secret:
        fields["client_secret"] = client_secret
    return {}, fields


def _apply_tokens(record: dict[str, Any], token: dict[str, Any]) -> None:
    access = token.get("access_token")
    if not access or not isinstance(access, str):
        raise OAuthError("token response is missing access_token")
    record["access_token"] = access
    record["token_type"] = str(token.get("token_type") or "Bearer")
    if token.get("refresh_token"):
        record["refresh_token"] = str(token["refresh_token"])
    if token.get("scope"):
        record["scope"] = str(token["scope"])
    expires_in = token.get("expires_in")
    if expires_in is not None:
        try:
            record["expires_at"] = time.time() + float(expires_in)
        except (TypeError, ValueError):
            record.pop("expires_at", None)
    else:
        record.pop("expires_at", None)
    record["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_fresh(record: dict[str, Any]) -> bool:
    if not record.get("access_token"):
        return False
    exp = record.get("expires_at")
    if exp is None:
        return True
    try:
        return float(exp) - REFRESH_MARGIN_S > time.time()
    except (TypeError, ValueError):
        return False


def _load_bucket(data: dict[str, Any]) -> dict[str, Any]:
    bucket = data.get("mcp_oauth")
    if not isinstance(bucket, dict):
        bucket = {}
        data["mcp_oauth"] = bucket
    return bucket


def get_record(server_url: str, store: auth.Store | None = None) -> dict[str, Any] | None:
    key = normalize_server_url(server_url)
    st = store or auth.Store()
    try:
        data = st.load()
    except (OSError, ValueError):
        return None
    bucket = data.get("mcp_oauth")
    if not isinstance(bucket, dict):
        return None
    rec = bucket.get(key)
    return rec if isinstance(rec, dict) else None


def has_token(server_url: str, store: auth.Store | None = None) -> bool:
    rec = get_record(server_url, store=store)
    return bool(rec and (rec.get("access_token") or rec.get("refresh_token")))


def login(server_url: str, *, spec: dict[str, Any] | None = None, store: auth.Store | None = None,
          port: int = 0, scope: str | None = None, open_browser: Callable[[str], Any] | None = None,
          notify: Callable[[str], Any] = print, timeout: float = 300.0,
          http_timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """Run OAuth 2.1 Authorization Code + PKCE S256 login for an HTTP MCP server and save tokens in auth.json."""
    validate_url(server_url, "server URL")
    st = store or auth.Store()
    key = normalize_server_url(server_url)
    meta = discover(server_url, timeout=http_timeout)

    static_id, static_secret, static_scope = _static_client(spec)
    verifier = auth.b64url(secrets.token_bytes(32))
    challenge = auth.b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    state = secrets.token_urlsafe(32)

    cb = _LoopbackCallback(state, port=port)
    try:
        client_id = static_id
        client_secret = static_secret
        auth_method: str | None = None
        if not client_id:
            if meta.get("registration_endpoint"):
                reg = register_client(meta["registration_endpoint"], cb.redirect_uri, timeout=http_timeout)
                client_id = str(reg["client_id"])
                client_secret = str(reg["client_secret"]) if reg.get("client_secret") else None
                auth_method = str(reg["token_endpoint_auth_method"]) if reg.get("token_endpoint_auth_method") else None
            else:
                existing = get_record(server_url, store=st)
                if existing and existing.get("client_id"):
                    client_id = str(existing["client_id"])
                    client_secret = str(existing["client_secret"]) if existing.get("client_secret") else None
                    auth_method = existing.get("token_endpoint_auth_method")
                else:
                    raise OAuthError(
                        "server does not advertise Dynamic Client Registration; set oauth.client_id in config.json"
                    )

        use_scope = (scope or static_scope or meta.get("scope") or "").strip()
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": cb.redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
        }
        if use_scope:
            params["scope"] = use_scope
        if meta.get("resource"):
            params["resource"] = str(meta["resource"])

        sep = "&" if "?" in meta["authorization_endpoint"] else "?"
        auth_url = f"{meta['authorization_endpoint']}{sep}{urllib.parse.urlencode(params)}"
        notify(f"Open this URL in your browser to sign in:\n{auth_url}")
        if open_browser is None:
            import webbrowser
            open_browser = webbrowser.open
        open_browser(auth_url)

        if not cb.done.wait(timeout):
            raise OAuthError("timed out waiting for the OAuth callback")
        result = cb.result
    finally:
        cb.close()

    if result.get("error"):
        desc = result.get("error_description")
        raise OAuthError(f"sign-in was not completed ({result['error']}" + (f": {desc})" if desc else ")"))
    if not secrets.compare_digest(result.get("state") or "", state):
        raise OAuthError("OAuth state mismatch")

    headers, auth_fields = _token_auth_headers_and_fields(client_id, client_secret, auth_method)
    form: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": result["code"],
        "redirect_uri": cb.redirect_uri,
        "code_verifier": verifier,
        **auth_fields,
    }
    if meta.get("resource"):
        form["resource"] = str(meta["resource"])

    try:
        token = _post_form(meta["token_endpoint"], form, headers=headers, timeout=http_timeout)
    except urllib.error.HTTPError as exc:
        code = auth.error_code(exc.read().decode("utf-8", "replace"))
        raise OAuthError(f"token exchange failed (HTTP {exc.code}, {code or 'no error code'})") from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise OAuthError(f"token exchange failed ({exc})") from None

    record: dict[str, Any] = {
        "url": server_url,
        "issuer": meta["issuer"],
        "authorization_endpoint": meta["authorization_endpoint"],
        "token_endpoint": meta["token_endpoint"],
        "client_id": client_id,
    }
    if client_secret:
        record["client_secret"] = client_secret
    if auth_method:
        record["token_endpoint_auth_method"] = auth_method
    if meta.get("revocation_endpoint"):
        record["revocation_endpoint"] = meta["revocation_endpoint"]
    if meta.get("registration_endpoint"):
        record["registration_endpoint"] = meta["registration_endpoint"]
    if meta.get("resource"):
        record["resource"] = meta["resource"]
    _apply_tokens(record, token)

    with st._locked():
        data = st.load()
        _load_bucket(data)[key] = record
        st.save(data)
    return record


def refresh_access_token(server_url: str, *, spec: dict[str, Any] | None = None,
                         store: auth.Store | None = None, failed_token: str | None = None,
                         timeout: float = DEFAULT_TIMEOUT_S) -> str | None:
    """Refresh the stored token for *server_url* under auth.lock. Returns the new access token or None."""
    st = store or auth.Store()
    key = normalize_server_url(server_url)
    static_id, static_secret, _ = _static_client(spec)

    with st._locked():
        data = st.load()
        bucket = _load_bucket(data)
        rec = bucket.get(key)
        if not isinstance(rec, dict):
            return None
        # Another process may have already refreshed while we waited for the lock.
        if _is_fresh(rec) and (failed_token is None or rec.get("access_token") != failed_token):
            return str(rec["access_token"])
        refresh_tok = rec.get("refresh_token")
        token_ep = rec.get("token_endpoint")
        client_id = static_id or rec.get("client_id")
        client_secret = static_secret or rec.get("client_secret")
        if not refresh_tok or not token_ep or not client_id:
            return None

        headers, auth_fields = _token_auth_headers_and_fields(
            str(client_id), str(client_secret) if client_secret else None, rec.get("token_endpoint_auth_method")
        )
        form: dict[str, str] = {
            "grant_type": "refresh_token",
            "refresh_token": str(refresh_tok),
            **auth_fields,
        }
        if rec.get("resource"):
            form["resource"] = str(rec["resource"])

        try:
            token = _post_form(str(token_ep), form, headers=headers, timeout=timeout)
        except urllib.error.HTTPError as exc:
            code = auth.error_code(exc.read().decode("utf-8", "replace"))
            if code in TERMINAL_REFRESH_ERRORS or (exc.code in (400, 401) and code is None):
                for k in ("access_token", "refresh_token", "expires_at"):
                    rec.pop(k, None)
                st.save(data)
            return None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None

        try:
            _apply_tokens(rec, token)
        except OAuthError:
            return None
        st.save(data)
        return str(rec["access_token"])


def get_access_token(server_url: str, *, spec: dict[str, Any] | None = None,
                     store: auth.Store | None = None, timeout: float = DEFAULT_TIMEOUT_S) -> str | None:
    """Return a usable Bearer access token for *server_url*, refreshing if near expiry, or None."""
    rec = get_record(server_url, store=store)
    if not rec:
        return None
    if _is_fresh(rec):
        return str(rec["access_token"])
    if rec.get("refresh_token"):
        return refresh_access_token(server_url, spec=spec, store=store, timeout=timeout)
    return None


def logout(server_url: str, *, store: auth.Store | None = None, timeout: float = 10.0) -> bool:
    """Remove stored OAuth tokens for *server_url* (revoking best-effort). Returns whether anything was removed."""
    st = store or auth.Store()
    key = normalize_server_url(server_url)
    with st._locked():
        data = st.load()
        bucket = _load_bucket(data)
        rec = bucket.pop(key, None)
        if not isinstance(rec, dict):
            return False
        st.save(data)

    rev_ep = rec.get("revocation_endpoint")
    tok = rec.get("refresh_token") or rec.get("access_token")
    client_id = rec.get("client_id")
    if rev_ep and tok and client_id:
        try:
            headers, auth_fields = _token_auth_headers_and_fields(
                str(client_id), str(rec["client_secret"]) if rec.get("client_secret") else None,
                rec.get("token_endpoint_auth_method"),
            )
            _post_form(str(rev_ep), {"token": str(tok), **auth_fields}, headers=headers, timeout=timeout)
        except Exception:  # noqa: BLE001
            pass
    return True
