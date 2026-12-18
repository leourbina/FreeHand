"""OAuth 2.1 (Authorization Code + PKCE S256) for HTTP MCP servers.

Implements RFC 9728 Protected Resource Metadata discovery, RFC 8414 / OIDC Authorization Server Metadata discovery,
RFC 7591 Dynamic Client Registration, RFC 8707 resource indicators, loopback redirect callback on 127.0.0.1, and
token storage/refresh in $FREEHAND_HOME/auth.json (mode 0600) under the "mcp_oauth" key. Standard library only.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Iterator

from freehand import __version__, mcp
from freehand.runtime import auth

CALLBACK_PATH = "/callback"
REFRESH_MARGIN_S = 60
DEFAULT_TIMEOUT_S = 30.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
TERMINAL_REFRESH_ERRORS = {
    "invalid_grant", "invalid_token", "invalid_client", "unauthorized_client",
    "invalid_refresh_token", "refresh_token_expired", "refresh_token_invalidated", "refresh_token_reused",
}

_BEARER = re.compile(r"[a-zA-Z0-9._~+/-]+=*")
MAX_RESPONSE_BYTES = 1 << 20


class OAuthError(Exception):
    """What went wrong during MCP OAuth discovery, sign-in, or token refresh."""


def validate_url(url: str, label: str = "URL", *, server_url: str | None = None) -> str:
    """Only an explicitly configured local server can use loopback OAuth endpoints."""
    if not isinstance(url, str) or not url:
        raise OAuthError(f"missing {label}")
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        raise OAuthError(f"invalid {label}") from None
    if (not host or port == 0 or not re.fullmatch(r"(?:[\w.-]+|\[[0-9a-fA-F:.]+\])(?::[0-9]+)?", parsed.netloc)
            or not url.isascii() or not url.isprintable() or any(c in url for c in " #\\")):
        raise OAuthError(f"invalid {label}")
    local = host in LOOPBACK_HOSTS
    if local and server_url and urllib.parse.urlsplit(server_url).hostname not in LOOPBACK_HOSTS:
        raise OAuthError(f"refusing loopback {label} for a remote MCP server")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
        raise OAuthError(f"refusing non-HTTPS {label} (only https:// or loopback http:// is allowed)")
    return url


def normalize_server_url(url: str) -> str:
    """Keep distinct paths and queries separate, even when only a trailing slash differs."""
    parsed = urllib.parse.urlsplit(validate_url(url, "server URL"))
    host = parsed.hostname
    if ":" in host:
        host = f"[{host}]"
    if parsed.port and parsed.port != (443 if parsed.scheme == "https" else 80):
        host += f":{parsed.port}"
    return urllib.parse.urlunsplit((parsed.scheme, host, parsed.path or "/", parsed.query, ""))


def _request_json(url: str, timeout: float, data: bytes | None = None,
                  headers: dict[str, str] | None = None) -> dict[str, Any]:
    validate_url(url, "endpoint URL")
    req = urllib.request.Request(url, data=data, headers={
        "Accept": "application/json", "User-Agent": auth.USER_AGENT, **(headers or {}),
    })
    # The same no-redirect opener protects client credentials, authorization codes and refresh tokens.
    with mcp._OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise OAuthError("OAuth response exceeds 1 MiB")
    obj = json.loads(raw) if raw.strip() else {}
    if not isinstance(obj, dict):
        raise OAuthError("expected an OAuth JSON object")
    return obj


def _post_form(url: str, fields: dict[str, str], headers: dict[str, str] | None = None,
               timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    return _request_json(url, timeout, urllib.parse.urlencode(fields).encode("ascii"),
                         {"Content-Type": "application/x-www-form-urlencoded", **(headers or {})})


def _error_code(exc: urllib.error.HTTPError) -> str | None:
    with exc:
        try:
            code = auth.error_code(exc.read(8192).decode("utf-8", "replace"))
        except (OSError, HTTPException, RecursionError):
            return None
    return code if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,64}", code) else None


def parse_www_authenticate(header_values: list[str] | str | None) -> dict[str, str]:
    """Extract Bearer challenge parameters from WWW-Authenticate header(s)."""
    values = [header_values] if isinstance(header_values, str) else header_values or []
    for raw in values:
        params: dict[str, str] = {}
        bearer = False
        # A quoted realm may contain a comma and even the name of another authentication scheme.
        for item in urllib.request.parse_http_list(raw):
            scheme = re.match(r"^([\w-]+)\s+([^\s=].*)", item)
            if scheme:
                if params:
                    break
                bearer = scheme[1].lower() == "bearer"
                item = scheme[2]
            if not bearer:
                continue
            key, sep, value = item.partition("=")
            key, value = key.strip().lower(), value.strip()
            if sep and key and value:
                if key in params:
                    raise OAuthError("duplicate Bearer challenge parameter")
                params[key] = value[1:-1] if value.startswith('"') and value.endswith('"') else value
        if params:
            return params
    return {}


def _probe_www_authenticate(server_url: str, timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, str]:
    """Send an unauthenticated MCP initialize probe to read a 401 WWW-Authenticate header if present."""
    validate_url(server_url, "server URL")
    payload = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": mcp.PROTOCOL, "capabilities": {},
                   "clientInfo": {"name": "freehand", "version": __version__}},
    }).encode("utf-8")
    req = urllib.request.Request(
        server_url, data=payload, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                 "User-Agent": auth.USER_AGENT},
    )
    try:
        with mcp._OPENER.open(req, timeout=timeout):
            return {}
    except urllib.error.HTTPError as exc:
        with exc:
            if exc.code == 401:
                return parse_www_authenticate(exc.headers.get_all("WWW-Authenticate"))
            if 300 <= exc.code < 400:
                raise OAuthError(f"the MCP server redirected (HTTP {exc.code}); check the configured URL") from None
        return {}
    except (OSError, HTTPException, ValueError):
        raise OAuthError("could not reach the MCP server to discover OAuth settings") from None


def _origin(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


def _prm_candidates(server_url: str, advertised: str | None) -> list[str]:
    urls: list[str] = []
    if advertised:
        urls.append(validate_url(advertised, "resource_metadata URL", server_url=server_url))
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


def _metadata(url: str, timeout: float) -> dict[str, Any]:
    try:
        return _request_json(url, timeout)
    except urllib.error.HTTPError as exc:
        exc.close()
    except (OSError, HTTPException, ValueError, RecursionError):
        pass
    return {}


def discover(server_url: str, www_authenticate: dict[str, str] | None = None,
             timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """Discover the resource and issuer, checking both identities before accepting any endpoints."""
    validate_url(server_url, "server URL")
    challenge = www_authenticate if www_authenticate is not None else _probe_www_authenticate(server_url, timeout)
    advertised = challenge.get("resource_metadata")
    origin = _origin(server_url)
    resource = server_url
    issuer = origin
    prm: dict[str, Any] = {}
    for candidate in _prm_candidates(server_url, advertised):
        data = _metadata(candidate, timeout)
        if "authorization_servers" not in data and "resource" not in data:
            continue
        # A root well-known document can describe the origin. A challenge is for this exact resource.
        allowed = {normalize_server_url(server_url)}
        if candidate != advertised and candidate == f"{origin}/.well-known/oauth-protected-resource":
            allowed.add(normalize_server_url(origin))
        resource = data.get("resource", server_url)
        if normalize_server_url(resource) not in allowed:
            raise OAuthError("OAuth resource does not match the MCP server URL")
        servers = data.get("authorization_servers")
        if not isinstance(servers, list) or not servers:
            raise OAuthError("protected resource metadata is missing authorization_servers")
        issuer = validate_url(servers[0], "authorization server URL", server_url=server_url)
        if "?" in issuer:
            raise OAuthError("the OAuth issuer must not have a query")
        prm = data
        break

    for candidate in _as_metadata_candidates(issuer):
        meta = _metadata(candidate, timeout)
        if meta.get("authorization_endpoint") and meta.get("token_endpoint"):
            break
    else:
        raise OAuthError("could not discover OAuth metadata for this MCP server")
    if meta.get("issuer") != issuer:
        raise OAuthError("authorization server metadata does not match the expected issuer")
    methods = meta.get("code_challenge_methods_supported")
    if not isinstance(methods, list) or "S256" not in methods:
        raise OAuthError("authorization server does not advertise PKCE S256")

    scope = challenge.get("scope") or ""
    if not scope and isinstance(prm.get("scopes_supported"), list):
        scope = " ".join(s for s in prm["scopes_supported"] if isinstance(s, str) and s.strip())
    result = {
        "issuer": issuer, "resource": resource, "scope": scope,
        "require_iss": meta.get("authorization_response_iss_parameter_supported") is True,
        "token_endpoint_auth_methods_supported": meta.get("token_endpoint_auth_methods_supported"),
    }
    for key in ("authorization_endpoint", "token_endpoint", "registration_endpoint", "revocation_endpoint"):
        result[key] = validate_url(meta[key], key, server_url=server_url) if meta.get(key) else None
    return result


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
        data = _request_json(registration_endpoint, timeout, json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
    except urllib.error.HTTPError as exc:
        exc.close()
        raise OAuthError(f"dynamic client registration failed (HTTP {exc.code})") from None
    except (OSError, HTTPException, ValueError, RecursionError):
        raise OAuthError("dynamic client registration failed") from None
    if not isinstance(data.get("client_id"), str) or not data["client_id"].strip():
        raise OAuthError("dynamic client registration response is missing client_id")
    return data


class _LoopbackCallback:
    """One pending authorization, bound to the exact IPv4 loopback redirect URI."""

    def __init__(self, state: str, port: int = 0) -> None:
        self.result: dict[str, str] = {}
        self.done = threading.Event()
        lock = threading.Lock()
        cb = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass  # The request line contains the authorization code.

            def _page(self, status: int, text: str) -> None:
                body = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path, _, query = self.path.partition("?")
                if path != CALLBACK_PATH or self.headers.get_all("Host") != [f"127.0.0.1:{cb.port}"]:
                    self._page(404, "Not found.")
                    return
                fields = urllib.parse.parse_qs(query, keep_blank_values=True)
                if any(len(fields.get(key, [])) > 1 for key in ("state", "code", "error", "iss")):
                    self._page(400, "Duplicate OAuth parameters.")
                    return
                q = {k: v[0] for k, v in fields.items()}
                given = q.get("state", "")
                if not given.isascii() or not secrets.compare_digest(given, state):
                    self._page(400, "State mismatch. Return to the original sign-in page.")
                    return
                if bool(q.get("code")) == bool(q.get("error")):
                    self._page(400, "Expected an authorization code or an error.")
                    return
                with lock:
                    if not cb.done.is_set():
                        cb.result = q
                        cb.done.set()
                if cb.result.get("error"):
                    self._page(400, "Sign-in was not completed. You can close this window.")
                else:
                    self._page(200, "Response received. Return to the terminal to check sign-in.")

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except (OSError, OverflowError) as exc:
            raise OAuthError(f"could not listen on 127.0.0.1:{port} ({exc})") from None
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self.port}{CALLBACK_PATH}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _static_client(spec: dict[str, Any] | None) -> dict[str, str]:
    spec = spec or {}
    config = spec.get("oauth") if isinstance(spec.get("oauth"), dict) else {}
    client = {}
    for key in ("client_id", "client_secret", "scope", "token_endpoint_auth_method"):
        value = config.get(key) or spec.get(key)
        if value:
            client[key] = mcp.expand(value).strip()
            if not client[key]:
                raise OAuthError(f"oauth.{key} is empty; check the environment variable in config.json")
    if client.get("client_secret") and not client.get("client_id"):
        raise OAuthError("set oauth.client_id with oauth.client_secret in config.json")
    return client


def _token_auth_headers_and_fields(client_id: str, client_secret: str | None,
                                   auth_method: str | None) -> tuple[dict[str, str], dict[str, str]]:
    if auth_method not in (None, "none", "client_secret_basic", "client_secret_post"):
        raise OAuthError("unsupported token endpoint authentication method")
    if auth_method in ("client_secret_basic", "client_secret_post") and not client_secret:
        raise OAuthError("the token endpoint requires a client secret")
    if client_secret and auth_method == "client_secret_basic":
        enc_id = urllib.parse.quote_plus(client_id)
        enc_sec = urllib.parse.quote_plus(client_secret)
        raw = base64.b64encode(f"{enc_id}:{enc_sec}".encode("ascii")).decode("ascii")
        return {"Authorization": f"Basic {raw}"}, {}
    fields = {"client_id": client_id}
    if client_secret and auth_method != "none":
        fields["client_secret"] = client_secret
    return {}, fields


def _apply_tokens(record: dict[str, Any], token: dict[str, Any]) -> None:
    access = token.get("access_token")
    if not isinstance(access, str) or not _BEARER.fullmatch(access):
        raise OAuthError("token response is missing a valid access_token")
    if str(token.get("token_type", "Bearer")).lower() != "bearer":
        raise OAuthError("the MCP server must issue Bearer tokens")
    if "refresh_token" in token and not isinstance(token["refresh_token"], str):
        raise OAuthError("invalid refresh_token in token response")
    expires_in = token.get("expires_in")
    if expires_in is not None:
        try:
            lifetime = float(expires_in)
        except (TypeError, ValueError, OverflowError):
            raise OAuthError("invalid expires_in in token response") from None
        if isinstance(expires_in, bool) or not math.isfinite(lifetime) or lifetime <= 0:
            raise OAuthError("invalid expires_in in token response")
        record["expires_at"] = time.time() + lifetime
        # A fixed one-minute margin would rotate a short-lived token on every MCP message.
        record["refresh_at"] = record["expires_at"] - min(REFRESH_MARGIN_S, lifetime / 10)
    else:
        record.pop("expires_at", None)
        record.pop("refresh_at", None)
    record.update(access_token=access, token_type="Bearer")
    for key in ("refresh_token", "scope"):
        if token.get(key):
            record[key] = token[key]


def _is_fresh(record: dict[str, Any]) -> bool:
    access = record.get("access_token")
    if not isinstance(access, str) or not _BEARER.fullmatch(access):
        return False
    if str(record.get("token_type", "Bearer")).lower() != "bearer":
        return False
    if record.get("expires_at") is None:
        return True
    try:
        until = float(record["expires_at"])
        if record.get("refresh_token"):
            until = min(until, float(record.get("refresh_at", until - REFRESH_MARGIN_S)))
        return math.isfinite(until) and time.time() < until
    except (TypeError, ValueError, OverflowError):
        return False


@contextlib.contextmanager
def _locked(store: auth.Store) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    try:
        with store._locked():
            data = store.load()
            bucket = data.setdefault("mcp_oauth", {})
            if not isinstance(bucket, dict):
                raise OAuthError("invalid mcp_oauth entry in auth.json")
            yield data, bucket
    except (OSError, ValueError, AttributeError, RecursionError):
        raise OAuthError("could not read or update auth.json") from None


def get_record(server_url: str, store: auth.Store | None = None) -> dict[str, Any] | None:
    try:
        key = normalize_server_url(server_url)
        bucket = (store or auth.Store()).load().get("mcp_oauth")
    except (OAuthError, OSError, ValueError, AttributeError, RecursionError):
        return None
    rec = bucket.get(key) if isinstance(bucket, dict) else None
    return rec if isinstance(rec, dict) else None


def has_token(server_url: str, store: auth.Store | None = None) -> bool:
    rec = get_record(server_url, store=store)
    return bool(rec and (_is_fresh(rec) or rec.get("refresh_token")))


def _client(meta: dict[str, Any], config: dict[str, str], existing: dict[str, Any] | None,
            redirect_uri: str, timeout: float) -> dict[str, str]:
    if config.get("client_id"):
        client = config
    elif meta.get("registration_endpoint"):
        client = register_client(meta["registration_endpoint"], redirect_uri, timeout=timeout)
    elif (existing and existing.get("client_id") and existing.get("issuer") == meta["issuer"]
          and existing.get("token_endpoint") == meta["token_endpoint"]):
        # Never offer credentials from an earlier registration to a newly discovered issuer.
        client = existing
    else:
        raise OAuthError("server does not advertise Dynamic Client Registration; set oauth.client_id in config.json")

    method = client.get("token_endpoint_auth_method")
    secret = client.get("client_secret")
    if secret is not None and not isinstance(secret, str):
        raise OAuthError("invalid client_secret in client registration")
    if not method:
        method = "client_secret_post" if secret else "none"
        supported = meta.get("token_endpoint_auth_methods_supported")
        if secret and isinstance(supported, list):
            if "client_secret_basic" in supported:
                method = "client_secret_basic"
            elif "client_secret_post" not in supported:
                raise OAuthError("the authorization server does not support client secret authentication")
    result = {"client_id": client["client_id"], "token_endpoint_auth_method": method}
    if secret and method != "none":
        result["client_secret"] = secret
    return result


def login(server_url: str, *, spec: dict[str, Any] | None = None, store: auth.Store | None = None,
          port: int = 0, scope: str | None = None, open_browser: Callable[[str], Any] | None = None,
          notify: Callable[[str], Any] = print, timeout: float = 300.0,
          http_timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """Run an explicit browser sign-in. Only the final store update holds the shared auth lock."""
    if not 0 <= port <= 65535:
        raise OAuthError("callback port must be between 0 and 65535")
    key = normalize_server_url(server_url)
    st = store or auth.Store()
    config = _static_client(spec)
    meta = discover(server_url, timeout=http_timeout)
    verifier = auth.b64url(secrets.token_bytes(32))
    challenge = auth.b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    state = secrets.token_urlsafe(32)

    with contextlib.closing(_LoopbackCallback(state, port=port)) as cb:
        client = _client(meta, config, get_record(server_url, st), cb.redirect_uri, http_timeout)
        headers, auth_fields = _token_auth_headers_and_fields(
            client["client_id"], client.get("client_secret"), client["token_endpoint_auth_method"]
        )
        params = {
            "response_type": "code", "client_id": client["client_id"], "redirect_uri": cb.redirect_uri,
            "code_challenge": challenge, "code_challenge_method": "S256", "state": state,
            "resource": meta["resource"],
        }
        use_scope = (scope or config.get("scope") or meta["scope"]).strip()
        if use_scope:
            params["scope"] = use_scope
        endpoint = meta["authorization_endpoint"]
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(endpoint).query, keep_blank_values=True)
        if query.keys() & (params.keys() | {"scope", "client_secret", "code_verifier"}):
            raise OAuthError("authorization endpoint contains conflicting OAuth parameters")
        sep = "&" if "?" in endpoint else "?"
        auth_url = f"{endpoint}{sep}{urllib.parse.urlencode(params)}"
        notify(f"Open this URL in your browser to sign in:\n{auth_url}")
        if open_browser is None:
            import webbrowser
            open_browser = webbrowser.open
        open_browser(auth_url)
        if not cb.done.wait(timeout):
            raise OAuthError("timed out waiting for the OAuth callback")
        result = cb.result

    if ("iss" in result or meta["require_iss"]) and result.get("iss") != meta["issuer"]:
        raise OAuthError("OAuth callback issuer mismatch")
    if result.get("error"):
        raise OAuthError("sign-in was not completed")
    form = {
        "grant_type": "authorization_code", "code": result["code"], "redirect_uri": cb.redirect_uri,
        "code_verifier": verifier, "resource": meta["resource"], **auth_fields,
    }
    try:
        token = _post_form(meta["token_endpoint"], form, headers=headers, timeout=http_timeout)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise OAuthError(f"token exchange failed (HTTP {exc.code})") from None
    except (OSError, HTTPException, ValueError, RecursionError):
        raise OAuthError("token exchange failed") from None

    record = {"url": server_url, **client}
    for field in ("issuer", "authorization_endpoint", "token_endpoint", "revocation_endpoint",
                  "registration_endpoint", "resource"):
        if meta.get(field):
            record[field] = meta[field]
    _apply_tokens(record, token)
    with _locked(st) as (data, bucket):
        bucket[key] = record
        st.save(data)
    return record


def refresh_access_token(server_url: str, *, spec: dict[str, Any] | None = None,
                         store: auth.Store | None = None, failed_token: str | None = None,
                         timeout: float = DEFAULT_TIMEOUT_S) -> str | None:
    """Refresh the stored token for *server_url* under auth.lock. Returns the new access token or None."""
    st = store or auth.Store()
    key = normalize_server_url(server_url)
    with _locked(st) as (data, bucket):
        rec = bucket.get(key)
        if not isinstance(rec, dict):
            return None
        # A concurrent command may already have rotated the refresh token while we waited.
        if _is_fresh(rec) and rec["access_token"] != failed_token:
            return rec["access_token"]
        if not rec.get("refresh_token") or not rec.get("token_endpoint") or not rec.get("client_id"):
            return None
        config = _static_client(spec)
        if config.get("client_id", rec["client_id"]) != rec["client_id"]:
            raise OAuthError("OAuth client ID changed; sign in again with `freehand mcp login`")
        endpoint = validate_url(rec["token_endpoint"], "token endpoint", server_url=server_url)
        headers, fields = _token_auth_headers_and_fields(
            rec["client_id"], config.get("client_secret") or rec.get("client_secret"),
            rec.get("token_endpoint_auth_method"),
        )
        form = {
            "grant_type": "refresh_token", "refresh_token": rec["refresh_token"],
            "resource": rec.get("resource") or server_url, **fields,
        }
        try:
            token = _post_form(endpoint, form, headers=headers, timeout=timeout)
        except urllib.error.HTTPError as exc:
            code = _error_code(exc)
            if exc.code in (400, 401) and code in TERMINAL_REFRESH_ERRORS:
                for k in ("access_token", "refresh_token", "expires_at", "refresh_at"):
                    rec.pop(k, None)
                st.save(data)
                return None
            raise OAuthError(f"token refresh failed (HTTP {exc.code})") from None
        except (OSError, HTTPException, ValueError, RecursionError):
            raise OAuthError("token refresh failed") from None
        _apply_tokens(rec, token)
        st.save(data)
        return rec["access_token"]


def access_tokens(server_url: str, *, spec: dict[str, Any] | None = None,
                  store: auth.Store | None = None, timeout: float = DEFAULT_TIMEOUT_S) -> Iterator[str | None]:
    """Yield the initial credential, then at most one replacement if the caller got a 401."""
    rec = get_record(server_url, store=store)
    if not rec or not (rec.get("access_token") or rec.get("refresh_token")):
        yield None
        return
    failed = None
    if _is_fresh(rec):
        failed = rec["access_token"]
        yield failed
    if rec.get("refresh_token"):
        fresh = refresh_access_token(server_url, spec=spec, store=store, failed_token=failed, timeout=timeout)
        if fresh:
            yield fresh


def get_access_token(server_url: str, *, spec: dict[str, Any] | None = None,
                     store: auth.Store | None = None, timeout: float = DEFAULT_TIMEOUT_S) -> str | None:
    """Return a usable Bearer token, refreshing near expiry, or None if sign-in is required."""
    return next(access_tokens(server_url, spec=spec, store=store, timeout=timeout), None)


def logout(server_url: str, *, store: auth.Store | None = None, timeout: float = 10.0) -> bool:
    """Forget locally even if the server is unavailable for revocation."""
    st = store or auth.Store()
    key = normalize_server_url(server_url)
    with _locked(st) as (data, bucket):
        rec = bucket.pop(key, None)
        if not isinstance(rec, dict):
            return False
        st.save(data)
    token = rec.get("refresh_token") or rec.get("access_token")
    if token and rec.get("revocation_endpoint") and rec.get("client_id"):
        try:
            endpoint = validate_url(rec["revocation_endpoint"], "revocation endpoint", server_url=server_url)
            headers, fields = _token_auth_headers_and_fields(
                rec["client_id"], rec.get("client_secret"), rec.get("token_endpoint_auth_method")
            )
            _post_form(endpoint, {"token": token, **fields}, headers=headers, timeout=timeout)
        except urllib.error.HTTPError as exc:
            exc.close()
        except (OAuthError, OSError, HTTPException, ValueError, RecursionError):
            pass
    return True
