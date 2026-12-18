"""One append-only JSONL inbox per session. Writers never need to take the readers' lock."""
from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

MAX_LINE_BYTES = 256 * 1024
Cursor = tuple[int, int]  # inode, byte offset after the last complete line
_LOCKS: weakref.WeakValueDictionary[Path, threading.Lock] = weakref.WeakValueDictionary()
_GUARD = threading.Lock()
_FLAGS = getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)

# Exclude C1 introducers from the string bodies so malformed, repeated starts cannot rescan the whole line.
_ESCAPES = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]|(?:\x1b\]|\x9d)[^\x07\x1b\x80-\x9f]*(?:\x07|\x1b\\|\x9c)"
    r"|(?:\x1b[PX^_]|[\x90\x98\x9e\x9f])[^\x1b\x80-\x9f]*(?:\x1b\\|\x9c)|\x1b[ -/]*[0-~]"
    r"|[\x00-\x08\x0b-\x1f\x7f-\x9f]"
)
_UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def inbox_path(d: Path) -> Path:
    return d / "inbox.jsonl"


def ack_path(d: Path) -> Path:
    return d / "inbox.ack.jsonl"


def offset_path(d: Path) -> Path:
    return d / ".inbox.offset"


def _file(path: Path, mode: str = "rb") -> BinaryIO:
    """A FIFO must not hang the turn, nor may an ack append to the target of a link."""
    writing = mode == "ab"
    if path.is_symlink():
        raise OSError("inbox path is a symbolic link")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND if writing else os.O_RDONLY
    fd = os.open(path, flags | _FLAGS, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or (writing and info.st_nlink != 1):
            raise OSError("expected a regular inbox file")
        return os.fdopen(fd, mode, buffering=0 if writing else -1)
    except BaseException:
        os.close(fd)
        raise


@contextlib.contextmanager
def _inbox_lock(d: Path) -> Iterator[None]:
    """Never wait here: a turn can own session.lock while an idle reader is about to submit."""
    with _GUARD:
        lock = _LOCKS.setdefault(d.resolve(), threading.Lock())
    if not lock.acquire(blocking=False):
        raise BlockingIOError
    try:
        if fcntl is not None:
            with _file(d / ".inbox.lock", "ab") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                yield
        elif os.name == "nt":
            import msvcrt
            with _file(d / ".inbox.lock", "ab") as f:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                yield  # closing the file releases the byte-range lock
        else:
            yield
    finally:
        lock.release()


def _lines(f: BinaryIO, limit: int) -> Iterator[bytes]:
    """Read only the bytes present on entry. Yield an empty record for a complete oversized line."""
    end = os.fstat(f.fileno()).st_size
    while f.tell() < end:
        line = f.readline(min(limit + 1, end - f.tell()))
        oversized = len(line) > limit
        while oversized and line and not line.endswith(b"\n") and f.tell() < end:
            line = f.readline(min(limit + 1, end - f.tell()))
        if not line.endswith(b"\n"):
            return
        yield b"" if oversized else line


def _object(raw: bytes) -> dict[str, Any]:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return {}
    return obj if isinstance(obj, dict) else {}


def parse_line(raw: bytes) -> dict[str, str] | None:
    if len(raw) > MAX_LINE_BYTES or not raw.endswith(b"\n"):
        return None
    obj = _object(raw)
    ident, text = obj.get("id"), obj.get("text")
    if not isinstance(ident, str) or not ident.strip() or _UNSAFE.search(ident):
        return None
    if not isinstance(text, str) or _SURROGATE.search(text):
        return None
    text = _ESCAPES.sub("", text)
    if not text.strip():
        return None
    msg = {"id": ident, "text": text}
    for key in ("from", "at"):
        value = obj.get(key)
        if isinstance(value, str):
            value = _UNSAFE.sub("", _ESCAPES.sub("", value)).strip()
            if value:
                msg[key] = value
    return msg


def format_message(msg: dict[str, str]) -> str:
    return f"[inbox from {msg['from']}] {msg['text']}" if msg.get("from") else msg["text"]


def read_acks(d: Path, candidates: set[str] | None = None) -> set[str]:
    """When checking a batch, memory use should not grow with the lifetime of the session."""
    found = set()
    try:
        with _file(ack_path(d)) as f:
            # Even a record almost entirely made of its ID gains a timestamp on acknowledgement.
            for raw in _lines(f, MAX_LINE_BYTES + 64):
                key = _object(raw).get("id")
                if isinstance(key, str) and (candidates is None or key in candidates):
                    found.add(key)
    except FileNotFoundError:
        pass
    return found


def _offset(d: Path, info: os.stat_result) -> int:
    try:
        with _file(offset_path(d)) as f:
            saved = _object(f.read(256))
    except FileNotFoundError:
        return 0
    off = saved.get("offset")
    if saved.get("ino") == info.st_ino and type(off) is int and 0 <= off <= info.st_size:
        return off
    return 0


def _save_offset(d: Path, cursor: Cursor) -> None:
    fd, name = tempfile.mkstemp(dir=d, prefix=".inbox.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"ino": cursor[0], "offset": cursor[1]}, f)
        os.replace(name, offset_path(d))
    finally:
        Path(name).unlink(missing_ok=True)


def _unread(d: Path) -> tuple[int, int, int] | None:
    try:
        info = inbox_path(d).lstat()
        if stat.S_ISREG(info.st_mode) and info.st_size:
            start = _offset(d, info)
            if start < info.st_size:
                return info.st_ino, start, info.st_size
    except OSError:
        return None
    return None


def has_pending_file(d: Path) -> bool:
    return _unread(d) is not None


def read_pending(d: Path) -> tuple[list[dict[str, str]], Cursor | None]:
    """Called under the reader lock. Never move the cursor beyond an unfinished write or unaccepted text."""
    if not has_pending_file(d):
        return [], None
    with _file(inbox_path(d)) as f:
        info = os.fstat(f.fileno())
        start = _offset(d, info)
        if start:
            f.seek(start - 1)
            if f.read(1) != b"\n":                # a damaged or stale cursor cannot split a record
                start = 0
                f.seek(0)
        offset = start
        batch: dict[str, dict[str, str]] = {}
        size = 0
        for line in _lines(f, MAX_LINE_BYTES):
            msg = parse_line(line)
            if msg and msg["id"] not in batch:
                if size + len(line) > MAX_LINE_BYTES:
                    break  # bound a batch even when writers outpace the model
                size += len(line)
                batch[msg["id"]] = msg
            offset = f.tell()
    cursor = (info.st_ino, offset)
    if batch:
        for key in read_acks(d, set(batch)):
            del batch[key]
        if batch:
            return list(batch.values()), cursor
    if offset != start:
        _save_offset(d, cursor)
    return [], None


def _windows_append(f: BinaryIO, data: bytes) -> int:
    """The Windows CRT implements O_APPEND as seek then write. Request an append from the kernel instead."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    handle = wintypes.HANDLE(msvcrt.get_osfhandle(f.fileno()))
    # Even a native append can become a size check and a separate write under Wine. Serialize helper writers
    # on one byte far beyond the data. Readers never touch it, and closing the handle releases it on failure.
    guard = Overlapped(OffsetHigh=0x40000000)
    if not ctypes.windll.kernel32.LockFileEx(handle, 2, 0, 1, 0, ctypes.byref(guard)):  # LOCKFILE_EXCLUSIVE_LOCK
        raise ctypes.WinError()
    end = Overlapped(Offset=0xffffffff, OffsetHigh=0xffffffff)
    written = wintypes.DWORD()
    if not ctypes.windll.kernel32.WriteFile(handle, data, len(data), ctypes.byref(written), ctypes.byref(end)):
        raise ctypes.WinError()
    return written.value


def _append_bytes(path: Path, data: bytes) -> None:
    with _file(path, "ab") as f:
        # Do not retry a short write after another writer's line.
        written = _windows_append(f, data) if os.name == "nt" else f.write(data)
        if written != len(data):
            raise OSError("incomplete append to inbox")


def ack(d: Path, ids: list[str], *, cursor: Cursor | None = None) -> None:
    """A crash between these writes re-reads the lines, but the recorded IDs suppress redelivery."""
    path = ack_path(d)
    prefix = b""
    try:
        with _file(path) as f:
            if os.fstat(f.fileno()).st_size:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    prefix = b"\n"  # isolate an interrupted receipt from the next complete one
    except FileNotFoundError:
        pass
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload = "".join(json.dumps({"id": key, "at": now}, ensure_ascii=False) + "\n" for key in ids)
    _append_bytes(path, prefix + payload.encode("utf-8"))
    if cursor is not None:
        with contextlib.suppress(OSError):  # the receipts are durable even if the offset needs rebuilding
            _save_offset(d, cursor)


def append(d: Path, text: str, *, msg_id: str | None = None, sender: str | None = None,
           at: str | None = None) -> dict[str, str]:
    stamp = at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    record = {"id": msg_id or uuid.uuid4().hex, "text": text, "at": stamp}
    if sender:
        record["from"] = sender
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    if len(line) > MAX_LINE_BYTES:
        raise ValueError(f"inbox message exceeds {MAX_LINE_BYTES} bytes")
    _append_bytes(inbox_path(d), line)
    return record


class Inbox:
    """A single reader for both idle wake-ups and the agent's between-step checks."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self._claim = contextlib.ExitStack()
        self._pending: tuple[list[str], Cursor] | None = None
        self._retry: list[str] = []
        self._scanned: tuple[int, int, int] | None = None
        self.on_accept: Callable[[], None] | None = None

    def _read(self, cfg: dict[str, Any]) -> list[dict[str, str]]:
        unread = _unread(self.dir)
        if self.pending or unread is None or unread == self._scanned:
            return []
        from freehand import session
        if not session.inbox_enabled(session_cfg=cfg):
            return []
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(_inbox_lock(self.dir))
                if self._retry:
                    ack(self.dir, self._retry)
                    self._retry = []
                messages, cursor = read_pending(self.dir)
                self._scanned = None if messages else unread  # don't keep scanning an unfinished line on every poll
                if cursor is not None:
                    # An idle turn is started on a worker thread. Keep other readers out until submit saves it.
                    self._claim = stack.pop_all()
                    self._pending = ([msg["id"] for msg in messages], cursor)
                return messages
        except OSError:
            return []

    @property
    def pending(self) -> bool:
        return self._pending is not None

    def release(self) -> None:
        """A rejected or cancelled start leaves every line pending."""
        self._pending = None
        self.on_accept = None
        self._claim.close()

    def accepted(self) -> None:
        if self._pending is None:
            return
        ids, cursor = self._pending
        on_accept = self.on_accept
        try:
            ack(self.dir, ids, cursor=cursor)
        except OSError:
            # A full disk must not start a fresh turn every time the watcher wakes.
            self._retry = ids
        finally:
            self.release()
        if on_accept:
            on_accept()

    def wake(self, cfg: dict[str, Any], start: Callable[[str], Any]) -> bool:
        """Called only while holding the interface's idle-to-busy lock."""
        messages = self._read(cfg)
        if not messages:
            return False
        try:
            if start("\n\n".join(format_message(m) for m in messages)) is False:
                self.release()
                return False
        except BaseException:
            self.release()
            raise
        return True

    def deliver(self, agent: Any) -> None:
        messages = self._read(agent.cfg)
        if not messages:
            return
        try:
            for msg in messages:
                text = format_message(msg)
                agent.items.append(agent.provider.user([{"type": "input_text", "text": text}]))
                agent.journal("user", text=text, queued=True, images=0, inbox_id=msg["id"],
                              **({"from": msg["from"]} if msg.get("from") else {}))
                agent.observe("delivered", text=text, images=[], source="inbox", inbox_id=msg["id"])
            agent.save_transcript()
            self.accepted()
        finally:
            self.release()


def drain(d: Path) -> list[dict[str, str]]:
    """Consume pending records synchronously, for readers that need no asynchronous handoff."""
    reader = Inbox(d)
    messages = reader._read({})
    reader.accepted()
    return messages
