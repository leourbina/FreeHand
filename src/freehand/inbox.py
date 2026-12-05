"""Per-session file inbox (<session>/inbox.jsonl + <session>/inbox.ack.jsonl).

External tools can append JSONL messages to <session>/inbox.jsonl:
    {"id": "<non-empty str>", "text": "<non-empty str>", "from": "<optional str>", "at": "<optional iso>"}

Freehand drains valid, unacknowledged messages atomically, records consumed IDs in inbox.ack.jsonl so retries never
double-deliver or cause wake loops, and never executes anything from the file. Standard library only.
"""
from __future__ import annotations

import contextlib
import json
import os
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
LOCK_FILE = ".inbox.lock"
DRAIN_PREFIX = ".inbox.draining."
MAX_LINE_BYTES = 256 * 1024
POLL_INTERVAL_S = 0.25


def inbox_path(session_dir: Path) -> Path:
    return session_dir / INBOX_FILE


def ack_path(session_dir: Path) -> Path:
    return session_dir / ACK_FILE


def lock_path(session_dir: Path) -> Path:
    return session_dir / LOCK_FILE


@contextlib.contextmanager
def _inbox_lock(session_dir: Path) -> Iterator[None]:
    """Serialize inbox drain/rotation and lock-aware appends per session directory."""
    session_dir.mkdir(parents=True, exist_ok=True)
    with open(lock_path(session_dir), "a+") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_UN)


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
    text = obj.get("text")
    if not isinstance(msg_id, str) or not msg_id.strip():
        return None
    if not isinstance(text, str) or not text.strip():
        return None
    msg: dict[str, Any] = {"id": msg_id, "text": text}
    sender = obj.get("from")
    if isinstance(sender, str) and sender.strip():
        msg["from"] = sender.strip()
    at = obj.get("at")
    if isinstance(at, str) and at.strip():
        msg["at"] = at.strip()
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


def _append_bytes(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        view = memoryview(data)
        written = 0
        while written < len(data):
            written += os.write(fd, view[written:])
    finally:
        os.close(fd)


def has_pending_file(session_dir: Path) -> bool:
    """Fast, lock-free check for whether inbox.jsonl has data or a prior drain file needs recovery."""
    try:
        if inbox_path(session_dir).stat().st_size > 0:
            return True
    except OSError:
        pass
    try:
        for name in os.listdir(session_dir):
            if name.startswith(DRAIN_PREFIX):
                return True
    except OSError:
        pass
    return False


def drain(session_dir: Path) -> list[dict[str, Any]]:
    """Atomically rotate and drain valid, unacknowledged messages from <session>/inbox.jsonl.

    Consumed IDs are appended to <session>/inbox.ack.jsonl before removing the rotated file so a crash
    never causes double-delivery, and concurrent O_APPEND writers never lose lines to a truncate.
    """
    if not has_pending_file(session_dir):
        return []
    with _inbox_lock(session_dir):
        files: list[Path] = []
        try:
            for name in sorted(os.listdir(session_dir)):
                if name.startswith(DRAIN_PREFIX):
                    files.append(session_dir / name)
        except OSError:
            pass
        src = inbox_path(session_dir)
        try:
            size = src.stat().st_size
        except OSError:
            size = 0
        if size > 0:
            draining = session_dir / f"{DRAIN_PREFIX}{os.getpid()}.{uuid.uuid4().hex[:8]}"
            try:
                os.replace(src, draining)
            except FileNotFoundError:
                pass
            else:
                files.append(draining)
        if not files:
            return []

        acked = read_acks(session_dir)
        messages: list[dict[str, Any]] = []
        ack_lines: list[bytes] = []
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        for path in files:
            try:
                with open(path, "rb") as f:
                    for raw in _iter_bounded_lines(f):
                        msg = parse_line(raw)
                        if msg is None or msg["id"] in acked:
                            continue
                        acked.add(msg["id"])
                        messages.append(msg)
                        ack_lines.append((json.dumps({"id": msg["id"], "at": now_iso},
                                                     ensure_ascii=False) + "\n").encode("utf-8"))
            except OSError:
                continue

        if ack_lines:
            _append_bytes(ack_path(session_dir), b"".join(ack_lines))

        for path in files:
            try:
                path.unlink()
            except OSError:
                pass

        return messages


def append(session_dir: Path, text: str, *, msg_id: str | None = None, sender: str | None = None,
           at: str | None = None) -> dict[str, Any]:
    """Append one message to <session>/inbox.jsonl under the inbox lock."""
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
    with _inbox_lock(session_dir):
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
        on_messages: Callable[[list[dict[str, Any]]], Any],
        *,
        is_idle: Callable[[], bool] = lambda: True,
        poll_interval: float = POLL_INTERVAL_S,
        name: str = "freehand-inbox",
    ) -> None:
        self.session_dir = session_dir
        self._on_messages = on_messages
        self._is_idle = is_idle
        self.poll_interval = poll_interval
        self._name = name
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
        msgs = drain(self.session_dir)
        if not msgs or self._stop.is_set():
            return False
        self._on_messages(msgs)
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.check_once()
            except Exception:  # noqa: BLE001  (an inbox delivery error must not kill the watcher)
                pass
            self._wakeup.wait(self.poll_interval)
            self._wakeup.clear()
