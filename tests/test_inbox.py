"""Per-session file inbox (inbox.jsonl + inbox.ack.jsonl) and process identity in session.json."""
from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path

from rich.console import Console

from fakes import FakeResponses, call, load_runtime, make_session, say
from freehand import control, inbox, session, ui


def _write_raw(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o644)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def _make_interactive_session(tmp_path: Path, monkeypatch, srv_url: str, *, inbox_opt: bool | None = None) -> tuple[Path, Path]:
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True)
    monkeypatch.setenv("FREEHAND_HOME", str(home))
    cfg: dict = {"api_base": srv_url, "auth": "none", "model": "fake", "stream": False}
    if inbox_opt is not None:
        cfg["session_inbox"] = inbox_opt
    (home / "config.json").write_text(json.dumps(cfg) + "\n", encoding="utf-8")
    session.set_trust(work, True)
    d = session.create(work, interactive=True)
    return d, work


# ---- parsing, limits, sanitization, and deduplication ------------------------------------------------------------- #
def test_malformed_and_oversized_lines_are_skipped(tmp_path):
    d = tmp_path / "sess"
    d.mkdir()
    oversized_text = "x" * (inbox.MAX_LINE_BYTES + 1024)
    lines = [
        b"not json at all\n",
        b"[1, 2, 3]\n",
        b'"just a string"\n',
        json.dumps({"text": "missing id"}).encode() + b"\n",
        json.dumps({"id": "", "text": "empty id"}).encode() + b"\n",
        json.dumps({"id": "   ", "text": "blank id"}).encode() + b"\n",
        json.dumps({"id": 123, "text": "non-str id"}).encode() + b"\n",
        json.dumps({"id": "no-text"}).encode() + b"\n",
        json.dumps({"id": "empty-text", "text": "   "}).encode() + b"\n",
        json.dumps({"id": "too-big", "text": oversized_text}).encode() + b"\n",
        json.dumps({"id": "ok-1", "text": "hello", "from": "ci", "at": "2026-12-05T16:00:00Z"}).encode() + b"\n",
        b"\xff\xfe\xfd\n",  # invalid UTF-8
        json.dumps({"id": "ok-2", "text": "world"}).encode() + b"\n",
    ]
    _write_raw(inbox.inbox_path(d), b"".join(lines))

    msgs = inbox.drain(d)
    assert [m["id"] for m in msgs] == ["ok-1", "ok-2"]
    assert msgs[0] == {"id": "ok-1", "text": "hello", "from": "ci", "at": "2026-12-05T16:00:00Z"}
    assert msgs[1] == {"id": "ok-2", "text": "world"}
    assert inbox.read_acks(d) == {"ok-1", "ok-2"}
    assert not inbox.has_pending_file(d)


def test_ansi_and_control_characters_are_stripped(tmp_path):
    d = tmp_path / "sess"
    d.mkdir()
    inbox.append(
        d,
        "\x1b[31mred\x1b[0m\x07 line1\r\n\tline2\x00\x1b]0;title\x07",
        msg_id="ansi-1",
        sender="\x1b[1mci\nspoof\x07\x1b[0m",
    )
    # Message that becomes empty after stripping ANSI/control chars is skipped.
    inbox.append(d, "\x1b[31m\x07\x00\x1b[0m", msg_id="ansi-empty")

    msgs = inbox.drain(d)
    assert len(msgs) == 1
    assert msgs[0]["id"] == "ansi-1"
    assert msgs[0]["from"] == "cispoof"
    assert msgs[0]["text"] == "red line1\n\tline2"
    assert inbox.format_message(msgs[0]) == "[inbox from cispoof] red line1\n\tline2"


def test_partial_line_waits_for_newline(tmp_path):
    d = tmp_path / "sess"
    d.mkdir()
    p = inbox.inbox_path(d)
    full = (json.dumps({"id": "part-1", "text": "complete me"}) + "\n").encode("utf-8")
    _write_raw(p, full[:15])
    assert inbox.drain(d) == []
    assert inbox.read_acks(d) == set()

    _write_raw(p, full[15:])
    msgs = inbox.drain(d)
    assert [m["id"] for m in msgs] == ["part-1"]
    assert msgs[0]["text"] == "complete me"
    assert inbox.read_acks(d) == {"part-1"}
    assert not inbox.has_pending_file(d)


def test_duplicate_ids_are_suppressed_and_do_not_wake_watcher(tmp_path):
    d = tmp_path / "sess"
    d.mkdir()
    inbox.append(d, "first copy", msg_id="dup-1", sender="bot")
    inbox.append(d, "second copy in same batch", msg_id="dup-1", sender="bot")
    inbox.append(d, "distinct", msg_id="msg-2")

    first = inbox.drain(d)
    assert [(m["id"], m["text"]) for m in first] == [("dup-1", "first copy"), ("msg-2", "distinct")]
    assert inbox.read_acks(d) == {"dup-1", "msg-2"}

    # Retry of an already-acked ID must be ignored and advance offset so watcher does not spin.
    called = []
    watcher = inbox.InboxWatcher(d, called.append, poll_interval=60.0)
    inbox.append(d, "retried", msg_id="dup-1")
    assert watcher.check_once() is False
    assert called == []
    assert not inbox.has_pending_file(d)


def test_concurrent_lockfree_o_append_writers_lose_nothing(tmp_path):
    """Real lock-free O_APPEND writers (never acquiring .inbox.lock) racing with drain() never lose lines."""
    d = tmp_path / "sess"
    d.mkdir()
    p = inbox.inbox_path(d)
    # Seed file so we can verify the inode is never unlinked/replaced.
    _write_raw(p, b"")
    orig_ino = p.stat().st_ino

    n_writers = 4
    per_writer = 50
    total = n_writers * per_writer
    start_barrier = threading.Barrier(n_writers + 1)
    done_writing = threading.Event()
    drained: list[str] = []
    errors: list[BaseException] = []

    def raw_writer(wid: int) -> None:
        try:
            start_barrier.wait()
            for i in range(per_writer):
                line = (json.dumps({"id": f"w{wid}-{i}", "text": f"msg {wid}-{i}"}) + "\n").encode("utf-8")
                _write_raw(p, line)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def drainer() -> None:
        try:
            start_barrier.wait()
            while not done_writing.is_set() or inbox.has_pending_file(d):
                for m in inbox.drain(d):
                    drained.append(m["id"])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    writers = [threading.Thread(target=raw_writer, args=(w,)) for w in range(n_writers)]
    reader = threading.Thread(target=drainer)
    for t in writers:
        t.start()
    reader.start()
    for t in writers:
        t.join(10)
    done_writing.set()
    reader.join(10)

    for m in inbox.drain(d):
        drained.append(m["id"])

    assert not errors
    assert p.stat().st_ino == orig_ino
    assert len(drained) == total
    assert len(set(drained)) == total
    assert inbox.read_acks(d) == set(drained)


# ---- mid-turn delivery in Agent.run_turn -------------------------------------------------------------------------- #
def test_mid_turn_inbox_drain_and_ack(tmp_path):
    py = (
        'python3 -c \'import json, os; '
        'open(os.path.join(os.environ["FREEHAND_SESSION"], "inbox.jsonl"), "a").write('
        'json.dumps({"id": "mid-1", "text": "build green", "from": "ci"}) + "\\n")\''
    )
    srv = FakeResponses([[call("bash", 1, command=py)], [say("Thanks for the update.")]])
    try:
        h = make_session(tmp_path, srv.url, max_turns=None)
        agent = load_runtime(h).Agent(h)
        agent.start()
        delivered: list[dict] = []
        agent.observer = lambda kind, data: delivered.append(data) if kind == "delivered" else None
        assert agent.submit("start work") == ("replied", "Thanks for the update.")
    finally:
        srv.close()

    assert len(srv.requests) == 2
    second_input = json.dumps(srv.requests[1]["input"])
    assert "[inbox from ci] build green" in second_input
    assert inbox.read_acks(h) == {"mid-1"}
    assert any(ev.get("source") == "inbox" and ev.get("inbox_id") == "mid-1" for ev in delivered)
    journal_lines = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    assert any(ev.get("kind") == "user" and ev.get("inbox_id") == "mid-1" and ev.get("from") == "ci"
               for ev in journal_lines)


# ---- idle wakeup in Controller and Interactive -------------------------------------------------------------------- #
def test_controller_idle_wakeup_and_clean_shutdown(tmp_path, monkeypatch):
    srv = FakeResponses([[say("Awake and handled.")]])
    done = threading.Event()
    events: list[dict] = []
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        c = control.Controller(d, work)
        assert c._inbox_watcher is not None
        assert c._inbox_watcher.is_alive()

        def on_event(ev: dict) -> None:
            events.append(ev)
            if ev.get("type") == "idle":
                done.set()

        c.listeners.append(on_event)
        inbox.append(d, "check deployment", msg_id="ctrl-1", sender="ops")
        c._inbox_watcher.poke()

        assert done.wait(5.0), "Controller did not wake and finish turn"
        assert len(srv.requests) == 1
        assert "[inbox from ops] check deployment" in json.dumps(srv.requests[0]["input"])
        assert inbox.read_acks(d) == {"ctrl-1"}
        assert any(ev.get("type") == "turn_end" and ev.get("status") == "replied" for ev in events)

        c.close()
        assert c.closed
        assert not c._inbox_watcher.is_alive()
    finally:
        srv.close()


def test_controller_control_error_leaves_message_unacked(tmp_path, monkeypatch):
    """If Controller.send() raises ControlError (e.g. locked_elsewhere), message stays unacked for retry."""
    srv = FakeResponses([[say("Delivered on retry.")]])
    done = threading.Event()
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        c = control.Controller(d, work)
        assert c._inbox_watcher is not None
        c._inbox_watcher.stop()
        watcher = inbox.InboxWatcher(d, c._on_inbox, is_idle=c._inbox_idle, manual_ack=True)

        orig_send = c.send
        fail_once = [True]

        def flaky_send(text, images=None, mode="steer", on_accepted=None):
            if fail_once[0]:
                fail_once[0] = False
                raise control.ControlError("locked elsewhere")
            return orig_send(text, images=images, mode=mode, on_accepted=on_accepted)

        monkeypatch.setattr(c, "send", flaky_send)
        c.listeners.append(lambda ev: done.set() if ev.get("type") == "idle" else None)

        inbox.append(d, "must not be lost", msg_id="retry-1")
        # First attempt fails with ControlError -> must NOT ack or advance offset.
        assert watcher.check_once() is False
        assert inbox.read_acks(d) == set()
        assert inbox.has_pending_file(d)

        # Second attempt succeeds -> delivers and acks.
        assert watcher.check_once() is True
        assert done.wait(5.0)
        assert inbox.read_acks(d) == {"retry-1"}
        assert "must not be lost" in json.dumps(srv.requests[0]["input"])
        c.close()
    finally:
        srv.close()


def test_interactive_idle_wakeup_and_clean_shutdown(tmp_path, monkeypatch):
    got_request = threading.Event()

    def reply_once(body: dict) -> list[dict]:
        got_request.set()
        return [say("Handled in TUI.")]

    srv = FakeResponses([reply_once])
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        app = ui.Interactive(d, work, console=Console(file=io.StringIO(), force_terminal=False, width=80))
        try:
            # Watcher is NOT started in __init__ (only in run() / start_inbox_watcher()).
            assert app._inbox_watcher is None

            app._started = True
            app.start_inbox_watcher()
            assert app._inbox_watcher is not None
            assert app._inbox_watcher.is_alive()

            inbox.append(d, "wake tui", msg_id="tui-1", sender="peer")
            app._inbox_watcher.poke()

            assert got_request.wait(5.0), "Interactive did not wake on inbox message"
            assert app.worker is not None
            app.worker.join(5.0)
            assert not app.busy
            assert "[inbox from peer] wake tui" in json.dumps(srv.requests[0]["input"])
            assert inbox.read_acks(d) == {"tui-1"}

            # Switching sessions via open() replaces the watcher cleanly when started.
            old_watcher = app._inbox_watcher
            d2 = session.create(work, interactive=True)
            app.open(d2)
            assert not old_watcher.is_alive()
            assert app._inbox_watcher is not None and app._inbox_watcher is not old_watcher
            assert app._inbox_watcher.session_dir == d2
        finally:
            watcher = app._inbox_watcher
            app.close()
            if watcher is not None:
                assert not watcher.is_alive()
    finally:
        srv.close()


# ---- opt-out setting: session_inbox = false ----------------------------------------------------------------------- #
def test_session_inbox_opt_out(tmp_path, monkeypatch):
    srv = FakeResponses([[call("bash", 1, command="echo hi")], [say("done")], [call("bash", 2, command="echo hi")], [say("done2")]])
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url, inbox_opt=False)
        meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        assert "inbox" not in meta
        assert meta["pid"] == os.getpid()

        c = control.Controller(d, work)
        try:
            assert c._inbox_watcher is None
        finally:
            c.close()

        app = ui.Interactive(d, work, console=Console(file=io.StringIO(), force_terminal=False, width=80))
        try:
            app._started = True
            app.start_inbox_watcher()
            assert app._inbox_watcher is None
        finally:
            app.close()

        # Agent.run_turn must not drain inbox.jsonl when session_inbox is false.
        inbox.append(d, "should stay untouched", msg_id="opt-out-1")
        agent = load_runtime(d).Agent(d)
        agent.start()
        assert agent.submit("go") == ("replied", "done")
        assert inbox.read_acks(d) == set()
        assert inbox.has_pending_file(d)
        assert "should stay untouched" not in json.dumps(srv.requests)

        # Even if session config.json has session_inbox: true, global session_inbox: false still disables it.
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        cfg["session_inbox"] = True
        (d / "config.json").write_text(json.dumps(cfg) + "\n", encoding="utf-8")
        agent.load_config()
        assert agent.submit("go again") == ("replied", "done2")
        assert inbox.read_acks(d) == set()
    finally:
        srv.close()


# ---- process identity in session.json ----------------------------------------------------------------------------- #
def test_session_json_records_pid_proc_start_and_inbox_on_create_and_attach(tmp_path, monkeypatch):
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.setenv("FREEHAND_HOME", str(home))

    d = session.create(work, interactive=True)
    data = json.loads((d / "session.json").read_text(encoding="utf-8"))
    assert data["pid"] == os.getpid()
    assert data["proc_start"] == session.process_start()
    assert isinstance(data["proc_start"], str) and len(data["proc_start"]) > 0
    assert data["inbox"] == 1

    # Simulate an older session.json written by another process.
    data["pid"] = 999999
    data["proc_start"] = "old-start"
    data.pop("inbox", None)
    (d / "session.json").write_text(json.dumps(data) + "\n", encoding="utf-8")

    session.attach(d)
    attached = json.loads((d / "session.json").read_text(encoding="utf-8"))
    assert attached["pid"] == os.getpid()
    assert attached["proc_start"] == session.process_start()
    assert attached["inbox"] == 1

    # Disabling session_inbox removes "inbox" on attach.
    (home / "config.json").write_text(json.dumps({"session_inbox": False}) + "\n", encoding="utf-8")
    session.attach(d)
    attached_off = json.loads((d / "session.json").read_text(encoding="utf-8"))
    assert "inbox" not in attached_off
    assert attached_off["pid"] == os.getpid()


def test_parse_proc_stat_start_handles_comm_with_spaces_and_parens():
    # Fields after ") ": 3=S, 4..21 (18 fields), 22=starttime ("987654321")
    after_comm = " ".join(["S"] + [str(i) for i in range(4, 22)] + ["987654321", "100", "200"])
    raw = f"4242 (my (weird) proc) {after_comm}\n"
    assert session._parse_proc_stat_start(raw) == "987654321"
    assert session._parse_proc_stat_start("malformed") is None


def test_process_start_none_fallback_on_unsupported_platform(monkeypatch):
    monkeypatch.setattr(session, "_PROC_START_CACHE", None)
    monkeypatch.setattr(session.sys, "platform", "win32")
    assert session.process_start() is None
