"""Per-session file inbox (<session>/inbox.jsonl + <session>/inbox.ack.jsonl).

External tools can append JSONL messages to <session>/inbox.jsonl using lock-free O_APPEND:
    {"id": "<non-empty str>", "text": "<non-empty str>", "from": "<optional str>", "at": "<optional iso>"}

Freehand reads inbox.jsonl in place from a persisted byte offset (advancing only past complete newline-terminated
lines so concurrent O_APPEND writers never lose data), records consumed IDs in inbox.ack.jsonl only after handoff
succeeds, strips terminal escape sequences and unsafe control characters, and never executes anything from the file.
Standard library only.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

INBOX_FILE = "inbox.jsonl"
ACK_FILE = "inbox.ack.jsonl"
OFFSET_FILE = ".inbox.offset"
LOCK_FILE = ".inbox.lock"
MAX_LINE_BYTES = 256 * 1024
POLL_INTERVAL_S = 0.25

_O_BINARY = getattr(os, "O_BINARY", 0)
_ANSI_RE = re.compile(
    r"\x1b\[[0-9;?<>=]*[ -/]*[@-~]"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|\x1b[()][A-Z0-9]"
    r"|\x1b[@-Z\\-_]"
)
_CTRL_ALL_RE = re.compile(r"[\x00-\x1f\x7f]")
_CTRL_TEXT_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

_INPROC_LOCKS_GUARD = threading.Lock()
_INPROC_LOCKS: dict[Path, threading.Lock] = {}

Cursor = tuple[int, int]  # (inode, byte_offset)


def inbox_path(session_dir: Path) -> Path:
    return session_dir / INBOX_FILE


def ack_path(session_dir: Path) -> Path:
    return session_dir / ACK_FILE


def offset_path(session_dir: Path) -> Path:
    return session_dir / OFFSET_FILE


def lock_path(session_dir: Path) -> Path:
    return session_dir / LOCK_FILE


def _thread_lock_for(session_dir: Path) -> threading.Lock:
    key = session_dir.resolve()
    with _INPROC_LOCKS_GUARD:
        lock = _INPROC_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INPROC_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _inbox_lock(session_dir: Path) -> Iterator[None]:
    """Serialize inbox offset/ack updates across threads and processes (with threading.Lock fallback on Windows)."""
    session_dir.mkdir(parents=True, exist_ok=True)
    tlock = _thread_lock_for(session_dir)
    with tlock:
        if fcntl is None:
            yield
            return
        with open(lock_path(session_dir), "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def _sanitize_from(value: str) -> str:
    cleaned = _CTRL_ALL_RE.sub("", _ANSI_RE.sub("", value))
    return cleaned.strip()


def _sanitize_text(value: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "")
    return _CTRL_TEXT_RE.sub("", _ANSI_RE.sub("", normalized))


def _iter_bounded_lines(f: Any, max_bytes: int = MAX_LINE_BYTES) -> Iterator[bytes]:
    """Yield lines up to *max_bytes* bytes, skipping oversized lines without buffering unbounded data."""
    while True:
        chunk = f.readline(max_bytes + 1)
        if not chunk:
            break
        if len(chunk) > max_bytes:
            while chunk and not chunk.endswith(b"\n"):
                chunk = f.readline(max_bytes + 1)
            continue
        yield chunk


def parse_line(raw: bytes) -> dict[str, Any] | None:
    """Parse one JSONL inbox line, returning None for oversized, malformed, or incomplete records."""
    if not raw or len(raw) > MAX_LINE_BYTES:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(obj, dict):
        return None
    msg_id = obj.get("id")
    raw_text = obj.get("text")
    if not isinstance(msg_id, str) or not msg_id.strip():
        return None
    if not isinstance(raw_text, str):
        return None
    text = _sanitize_text(raw_text)
    if not text.strip():
        return None
    msg: dict[str, Any] = {"id": msg_id, "text": text}
    raw_sender = obj.get("from")
    if isinstance(raw_sender, str):
        sender = _sanitize_from(raw_sender)
        if sender:
            msg["from"] = sender
    raw_at = obj.get("at")
    if isinstance(raw_at, str) and raw_at.strip():
        msg["at"] = _sanitize_from(raw_at)
    return msg


def read_acks(session_dir: Path) -> set[str]:
    """Return all message IDs previously recorded in <session>/inbox.ack.jsonl."""
    acked: set[str] = set()
    try:
        with open(ack_path(session_dir), "rb") as f:
            for raw in _iter_bounded_lines(f):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("id"), str) and obj["id"]:
                    acked.add(obj["id"])
    except OSError:
        pass
    return acked


def _read_cursor(session_dir: Path) -> Cursor | None:
    try:
        data = json.loads(offset_path(session_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    ino, off = data.get("ino"), data.get("offset")
    if isinstance(ino, int) and isinstance(off, int) and off >= 0:
        return (ino, off)
    return None


def _write_cursor(session_dir: Path, cursor: Cursor) -> None:
    path = offset_path(session_dir)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps({"ino": cursor[0], "offset": cursor[1]}) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_bytes(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_BINARY, 0o644)
    try:
        view = memoryview(data)
        written = 0
        while written < len(data):
            written += os.write(fd, view[written:])
    finally:
        os.close(fd)


def has_pending_file(session_dir: Path) -> bool:
    """Fast, lock-free check for whether inbox.jsonl has unread bytes beyond the persisted offset."""
    try:
        st = inbox_path(session_dir).stat()
    except OSError:
        return False
    if st.st_size == 0:
        return False
    saved = _read_cursor(session_dir)
    if saved is not None and saved[0] == st.st_ino and st.st_size <= saved[1]:
        return False
    return True


def read_pending(session_dir: Path) -> tuple[list[dict[str, Any]], Cursor | None]:
    """Read valid, unacknowledged complete lines from <session>/inbox.jsonl without acknowledging them yet.

    Returns (messages, cursor). Callers must pass *cursor* to ack() after handoff succeeds.
    If only malformed, oversized, or duplicate lines were present, the offset is advanced immediately so
    watchers do not spin.
    """
    if not has_pending_file(session_dir):
        return [], None
    with _inbox_lock(session_dir):
        src = inbox_path(session_dir)
        try:
            with open(src, "rb") as f:
                st = os.fstat(f.fileno())
                saved = _read_cursor(session_dir)
                start_offset = saved[1] if (saved is not None and saved[0] == st.st_ino and saved[1] <= st.st_size) else 0
                if st.st_size <= start_offset:
                    return [], None
                f.seek(start_offset)
                acked = read_acks(session_dir)
                messages: list[dict[str, Any]] = []
                new_offset = start_offset

                while True:
                    chunk = f.readline(MAX_LINE_BYTES + 1)
                    if not chunk:
                        break
                    if len(chunk) > MAX_LINE_BYTES:
                        # Skip oversized line without buffering unbounded data; only advance once \n arrives.
                        while chunk and not chunk.endswith(b"\n"):
                            chunk = f.readline(MAX_LINE_BYTES + 1)
                        if chunk.endswith(b"\n"):
                            new_offset = f.tell()
                        else:
                            break
                        continue
                    if not chunk.endswith(b"\n"):
                        # Partial write in progress: stop without advancing past this line.
                        break
                    new_offset = f.tell()
                    msg = parse_line(chunk)
                    if msg is None or msg["id"] in acked:
                        continue
                    acked.add(msg["id"])
                    messages.append(msg)
        except OSError:
            return [], None

        if new_offset == start_offset:
            return [], None
        cursor: Cursor = (st.st_ino, new_offset)
        if not messages:
            try:
                _write_cursor(session_dir, cursor)
            except OSError:
                pass
            return [], None
        return messages, cursor


def ack(session_dir: Path, ids: list[str], *, cursor: Cursor | None = None) -> None:
    """Append consumed message IDs to <session>/inbox.ack.jsonl and advance the persisted offset."""
    if not ids and cursor is None:
        return
    with _inbox_lock(session_dir):
        if ids:
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            payload = b"".join(
                (json.dumps({"id": msg_id, "at": now_iso}, ensure_ascii=False) + "\n").encode("utf-8")
                for msg_id in ids
            )
            _append_bytes(ack_path(session_dir), payload)
        if cursor is not None:
            saved = _read_cursor(session_dir)
            if saved is None or saved[0] != cursor[0] or cursor[1] > saved[1]:
                _write_cursor(session_dir, cursor)


def drain(session_dir: Path) -> list[dict[str, Any]]:
    """Read and immediately acknowledge all pending valid messages from <session>/inbox.jsonl."""
    messages, cursor = read_pending(session_dir)
    if messages:
        ack(session_dir, [m["id"] for m in messages], cursor=cursor)
    return messages


def append(session_dir: Path, text: str, *, msg_id: str | None = None, sender: str | None = None,
           at: str | None = None) -> dict[str, Any]:
    """Append one message to <session>/inbox.jsonl using O_APPEND."""
    record: dict[str, Any] = {
        "id": msg_id or uuid.uuid4().hex,
        "text": text,
    }
    if sender:
        record["from"] = sender
    record["at"] = at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    if len(line) > MAX_LINE_BYTES:
        raise ValueError(f"inbox message exceeds {MAX_LINE_BYTES} bytes")
    session_dir.mkdir(parents=True, exist_ok=True)
    _append_bytes(inbox_path(session_dir), line)
    return record


def format_message(msg: dict[str, Any]) -> str:
    """Render an inbox message for delivery to the agent, including optional sender label."""
    text = str(msg["text"])
    sender = msg.get("from")
    return f"[inbox from {sender}] {text}" if sender else text


class InboxWatcher:
    """Background watcher that wakes an idle session when valid messages appear in <session>/inbox.jsonl."""

    def __init__(
        self,
        session_dir: Path,
        on_messages: Callable[..., Any],
        *,
        is_idle: Callable[[], bool] = lambda: True,
        poll_interval: float = POLL_INTERVAL_S,
        name: str = "freehand-inbox",
        manual_ack: bool = False,
    ) -> None:
        self.session_dir = session_dir
        self._on_messages = on_messages
        self._is_idle = is_idle
        self.poll_interval = poll_interval
        self._name = name
        self._manual_ack = manual_ack
        self._stop = threading.Event()
        self._wakeup = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        self._thread.start()

    def poke(self) -> None:
        """Trigger an immediate check without waiting for poll_interval."""
        self._wakeup.set()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._wakeup.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread() and timeout > 0:
            t.join(timeout)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def check_once(self) -> bool:
        if self._stop.is_set() or not has_pending_file(self.session_dir):
            return False
        if not self._is_idle():
            return False
        msgs, cursor = read_pending(self.session_dir)
        if not msgs or self._stop.is_set():
            return False
        ids = [m["id"] for m in msgs]
        confirmed = [False]

        def confirm() -> None:
            if not confirmed[0]:
                confirmed[0] = True
                ack(self.session_dir, ids, cursor=cursor)

        if self._manual_ack:
            delivered = self._on_messages(msgs, confirm)
            return bool(delivered and confirmed[0])
        delivered = self._on_messages(msgs)
        if delivered is False:
            return False
        confirm()
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.check_once()
            except Exception:  # noqa: BLE001  (an inbox delivery error must not kill the watcher)
                pass
            self._wakeup.wait(self.poll_interval)
            self._wakeup.clear()
