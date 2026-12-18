"""Per-session file inbox (inbox.jsonl + inbox.ack.jsonl) and process identity in session.json."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from fakes import FakeResponses, call, load_runtime, make_session, run_runner, say
from repl_driver import Driver, wait_until
from rich.console import Console

from freehand import control, inbox, server, session, ui


def _write_raw(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o644)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def _make_interactive_session(tmp_path, monkeypatch, srv_url, *, inbox_opt=None):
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


def test_idle_poll_skips_an_unchanged_unfinished_line(tmp_path, monkeypatch):
    reader = inbox.Inbox(tmp_path)
    path = inbox.inbox_path(tmp_path)
    path.write_bytes(b'{"id":"line","text":"hello"}')
    assert not reader.wake({}, pytest.fail)
    with monkeypatch.context() as m:
        m.setattr(inbox, "read_pending", lambda *_: pytest.fail("rescanned the same bytes"))
        assert not reader.wake({}, pytest.fail)
    _write_raw(path, b"\n")
    started = []
    assert reader.wake({}, started.append)
    reader.accepted()
    assert started == ["hello"] and inbox.read_acks(tmp_path) == {"line"}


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
    reader = inbox.Inbox(d)
    inbox.append(d, "retried", msg_id="dup-1")
    assert not reader.wake({}, called.append)
    assert called == []
    assert not inbox.has_pending_file(d)


@pytest.mark.parametrize("raw", [False, True] if os.name == "posix" else [False])
def test_concurrent_lockfree_writers_lose_nothing(tmp_path, raw):
    """The helper and independent POSIX O_APPEND writers can race drain() without taking the readers' lock."""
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
                ident, text = f"w{wid}-{i}", f"msg {wid}-{i}"
                if raw:
                    _write_raw(p, (json.dumps({"id": ident, "text": text}) + "\n").encode("utf-8"))
                else:
                    inbox.append(d, text, msg_id=ident)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def drainer() -> None:
        try:
            start_barrier.wait()
            while not done_writing.is_set():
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
    assert not reader.is_alive() and not any(t.is_alive() for t in writers)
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
    events = []
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        c = control.Controller(d, work)
        try:
            def on_event(ev):
                events.append(ev)
                if ev.get("type") == "idle":
                    done.set()

            c.listeners.append(on_event)
            inbox.append(d, "check deployment", msg_id="ctrl-1", sender="ops")
            assert done.wait(10), "Controller did not wake and finish turn"
            assert len(srv.requests) == 1
            assert "[inbox from ops] check deployment" in json.dumps(srv.requests[0]["input"])
            assert inbox.read_acks(d) == {"ctrl-1"}
            assert any(ev.get("type") == "turn_end" and ev.get("status") == "replied" for ev in events)
        finally:
            c.close()
        assert c.closed and not c._watcher.is_alive()
        inbox.append(d, "after close", msg_id="ctrl-2")
        assert not c.check_inbox() and inbox.has_pending_file(d)
    finally:
        srv.close()


def test_controller_control_error_leaves_message_unacked(tmp_path, monkeypatch):
    srv = FakeResponses([[say("Delivered on retry.")]])
    monkeypatch.setattr(control, "WATCH_EVERY_S", 60)
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        c = control.Controller(d, work)
        try:
            inbox.append(d, "\t must not be lost \n", msg_id="retry-1")
            with monkeypatch.context() as m:
                m.setattr(c, "locked_elsewhere", lambda: True)
                assert not c.check_inbox()
            assert not inbox.read_acks(d) and inbox.has_pending_file(d)
            c.elsewhere = False
            assert c.check_inbox()
            c.worker.join(10)
            assert not c.busy and inbox.read_acks(d) == {"retry-1"}
            assert srv.requests[0]["input"][0]["content"][0]["text"].endswith("\t must not be lost \n")
        finally:
            c.close()
    finally:
        srv.close()


def test_interactive_idle_wakeup_preserves_draft_and_switches_sessions(tmp_path, monkeypatch):
    request = threading.Event()

    def reply(_):
        request.set()
        return [say("Handled in TUI.")]

    srv = FakeResponses([reply, reply])
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        driver = Driver(d, work)
        app = driver.app
        try:
            driver.send("unfinished draft")
            wait_until(lambda: app.prompt.buffer.text == "unfinished draft", what="draft")
            inbox.append(d, "wake tui", msg_id="tui-1", sender="peer")
            assert request.wait(10)
            driver.wait_idle()
            assert "[inbox from peer] wake tui" in driver.out
            assert "[inbox from peer] wake tui" in json.dumps(srv.requests[0]["input"])
            assert inbox.read_acks(d) == {"tui-1"}
            assert app.prompt.buffer.text == "unfinished draft"
            request.clear()
            driver.send("\x15/new\r")
            wait_until(lambda: app.dir != d and app._reading, what="a fresh prompt")
            inbox.append(d, "old session", msg_id="tui-2")
            inbox.append(app.dir, "new session", msg_id="tui-3")
            assert request.wait(10)
            driver.wait_idle()
            assert "new session" in json.dumps(srv.requests[1]["input"])
            assert inbox.read_acks(app.dir) == {"tui-3"}
            assert inbox.read_acks(d) == {"tui-1"}
        finally:
            driver.quit()
        assert app._stop.is_set() and not app.check_inbox()
    finally:
        srv.close()


# ---- opt-out setting: session_inbox = false ----------------------------------------------------------------------- #
def test_session_inbox_opt_out(tmp_path, monkeypatch):
    srv = FakeResponses([[call("bash", 1, command="echo hi")], [say("done")],
                         [call("bash", 2, command="echo hi")], [say("done2")]])
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url, inbox_opt=False)
        meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
        assert "inbox" not in meta
        assert meta["pid"] == os.getpid()

        c = control.Controller(d, work)
        try:
            assert c.agent.file_inbox is None
        finally:
            c.close()

        app = ui.Interactive(d, work, console=Console(file=io.StringIO(), force_terminal=False, width=80))
        assert app.agent.file_inbox is None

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
    if session.sys.platform.startswith(("linux", "darwin")):
        assert data["proc_start"]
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
    assert session._parse_proc_stat_start(raw.replace("987654321", "?")) is None
    assert session._parse_proc_stat_start("malformed") is None


def test_process_start_none_fallback_on_unsupported_platform(monkeypatch):
    monkeypatch.setattr(session, "_PROC_START_CACHE", None)
    monkeypatch.setattr(session.sys, "platform", "win32")
    assert session.process_start() is None


def test_inbox_can_check_settings_without_posix_owner_ids(tmp_path, monkeypatch):
    home = tmp_path / "non-posix"
    home.mkdir()
    home.chmod(0o755)
    monkeypatch.setenv("FREEHAND_HOME", str(home))
    with monkeypatch.context() as m:
        m.delattr(os, "getuid", raising=False)
        assert session.inbox_enabled(session_cfg={})
    (home / "config.json").write_text('{"session_inbox":false}')
    assert not session.inbox_enabled(session_cfg={})


def test_complete_lines_at_the_byte_limit_and_an_oversized_partial_line(tmp_path):
    path = inbox.inbox_path(tmp_path)
    prefix = b'{"id":"exact","text":"'
    suffix = b'"}\n'
    word = "é".encode()
    room = inbox.MAX_LINE_BYTES - len(prefix) - len(suffix)
    exact = prefix + word * (room // 2) + b"x" * (room % 2) + suffix
    assert len(exact) == inbox.MAX_LINE_BYTES
    path.write_bytes(exact + b"!" * (2 * inbox.MAX_LINE_BYTES + 3))
    assert [m["id"] for m in inbox.drain(tmp_path)] == ["exact"]
    assert inbox.drain(tmp_path) == []
    assert json.loads(inbox.offset_path(tmp_path).read_text())["offset"] == len(exact)
    _write_raw(path, b'{"id":"tail","text":"still part of the oversized record"}\n')
    _write_raw(path, exact.replace(b"exact", b"bigger"))
    inbox.append(tmp_path, "ok", msg_id="after")
    assert [m["id"] for m in inbox.drain(tmp_path)] == ["after"]
    assert not inbox.has_pending_file(tmp_path)
    with pytest.raises(ValueError):
        inbox.append(tmp_path, "é" * (inbox.MAX_LINE_BYTES // 2))


def test_reject_unsafe_ids_surrogates_and_deep_json_without_blocking_later_messages(tmp_path):
    path = inbox.inbox_path(tmp_path)
    path.write_bytes(b"[" * 3000 + b"]" * 3000 + b"\n")
    for obj in ({"id": "\x1b[2J", "text": "unsafe id"}, {"id": "\ud800", "text": "broken"},
                {"id": "bad", "text": "\udc00"}):
        _write_raw(path, json.dumps(obj).encode() + b"\n")
    inbox.append(tmp_path, "\x9b38:2:1:2:3mhi\x9d52;c;payload\x9c\x1bPctrl\x1b\\\x7f", msg_id="clean",
                 sender="bot\n\x85\u2028\u2029\x1b[0m")
    assert [inbox.format_message(m) for m in inbox.drain(tmp_path)] == ["[inbox from bot] hi"]
    assert inbox.read_acks(tmp_path) == {"clean"}
    inbox.append(tmp_path, "\x9d\x90" * 30000 + "text", msg_id="unterminated")
    assert [m["text"] for m in inbox.drain(tmp_path)] == ["text"]


def test_truncated_or_replaced_inbox_and_damaged_cursor_keep_acknowledged_ids(tmp_path):
    inbox.append(tmp_path, "first" * 50, msg_id="1")
    assert len(inbox.drain(tmp_path)) == 1
    path = inbox.inbox_path(tmp_path)
    path.write_bytes(b'{"id":"2","text":"new"}\n')
    assert [m["id"] for m in inbox.drain(tmp_path)] == ["2"]
    path.rename(tmp_path / "previous.jsonl")
    inbox.append(tmp_path, "duplicate", msg_id="2")
    inbox.append(tmp_path, "fresh", msg_id="3")
    assert [m["id"] for m in inbox.drain(tmp_path)] == ["3"]
    inbox.offset_path(tmp_path).write_bytes(b"[" * 10000)
    assert not inbox.drain(tmp_path)
    assert not inbox.has_pending_file(tmp_path)
    inbox.append(tmp_path, "recover", msg_id="4")
    inbox.offset_path(tmp_path).write_text(json.dumps({"ino": path.stat().st_ino, "offset": path.stat().st_size - 4}))
    assert [m["id"] for m in inbox.drain(tmp_path)] == ["4"]


@pytest.mark.skipif(os.name == "nt", reason="symbolic links can require privileges on Windows")
def test_reader_does_not_follow_links_or_wait_on_a_pipe(tmp_path):
    target = tmp_path / "outside"
    target.write_bytes(b'{"id":"unsafe","text":"ignore me"}\n')
    path = inbox.inbox_path(tmp_path)
    path.symlink_to(target)
    assert not inbox.drain(tmp_path)
    path.unlink()
    os.mkfifo(path)
    assert not inbox.drain(tmp_path)
    path.unlink()
    inbox.append(tmp_path, "real", msg_id="real")
    inbox.ack_path(tmp_path).symlink_to(target)
    assert not inbox.drain(tmp_path)
    assert target.read_bytes() == b'{"id":"unsafe","text":"ignore me"}\n'
    assert inbox.has_pending_file(tmp_path)


@pytest.mark.parametrize("fallback", [False, True])
def test_one_reader_owns_the_batch_until_a_worker_accepts_or_rejects_it(tmp_path, monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(inbox, "fcntl", None)
    a, b = inbox.Inbox(tmp_path), inbox.Inbox(tmp_path)
    inbox.append(tmp_path, "first", msg_id="1")
    started = []
    assert not b.wake({}, lambda _: False)
    assert a.wake({}, started.append)
    try:
        assert not b.wake({}, started.append)
        assert not inbox.read_acks(tmp_path)
    finally:
        a.release()
    assert b.wake({}, started.append)
    try:
        inbox.append(tmp_path, "next", msg_id="2")
        assert not a.wake({}, started.append)
        assert not inbox.read_acks(tmp_path)
        worker = threading.Thread(target=b.accepted)
        worker.start()
        worker.join(10)
        assert not worker.is_alive()
    finally:
        b.release()
    assert inbox.read_acks(tmp_path) == {"1"}
    assert [m["id"] for m in inbox.drain(tmp_path)] == ["2"]
    assert started == ["first", "first"]


@pytest.mark.skipif(inbox.fcntl is None and os.name != "nt", reason="platform has no interprocess file lock")
def test_another_process_cannot_consume_a_batch_during_handoff(tmp_path):
    reader = inbox.Inbox(tmp_path)
    inbox.append(tmp_path, "one turn", msg_id="pending")
    assert reader.wake({}, lambda _: None)
    probe = ("import sys; from pathlib import Path; from freehand import inbox; "
             "print([m['id'] for m in inbox.drain(Path(sys.argv[1]))])")

    def consume():
        return subprocess.check_output([sys.executable, "-c", probe, str(tmp_path)], text=True, timeout=10).strip()

    try:
        assert consume() == "[]"
        assert not inbox.read_acks(tmp_path)
    finally:
        reader.release()
    assert consume() == "['pending']"
    assert inbox.read_acks(tmp_path) == {"pending"}


def test_interrupted_receipt_and_failed_cursor_save_do_not_replay_a_saved_turn(tmp_path, monkeypatch):
    inbox.ack_path(tmp_path).write_bytes(b'{"id":')
    inbox.append(tmp_path, "saved", msg_id="complete")

    def fail(*args):
        raise OSError("no space for a cursor")

    with monkeypatch.context() as m:
        m.setattr(inbox, "_save_offset", fail)
        assert [msg["id"] for msg in inbox.drain(tmp_path)] == ["complete"]
    assert inbox.read_acks(tmp_path) == {"complete"}
    assert not inbox.drain(tmp_path)
    assert not inbox.has_pending_file(tmp_path)


def test_ack_write_error_retries_the_receipt_without_starting_another_turn(tmp_path, monkeypatch):
    reader = inbox.Inbox(tmp_path)
    inbox.append(tmp_path, "once", msg_id="1")
    calls = []

    def fail(*args):
        raise OSError("full disk")

    with monkeypatch.context() as m:
        m.setattr(inbox, "_append_bytes", fail)
        assert reader.wake({}, calls.append)
        reader.accepted()
        assert not reader.wake({}, calls.append)
        assert not inbox.read_acks(tmp_path)
    assert not reader.wake({}, calls.append)
    assert calls == ["once"] and inbox.read_acks(tmp_path) == {"1"}


def test_no_receipt_before_idle_submit_saves_the_transcript(tmp_path, monkeypatch):
    srv = FakeResponses([[say("saved")]])
    saving, release = threading.Event(), threading.Event()
    monkeypatch.setattr(control, "WATCH_EVERY_S", 60)
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        c = control.Controller(d, work)
        original = c.agent.save_transcript

        def paused_save(*args, **kwargs):
            saving.set()
            assert release.wait(10)
            return original(*args, **kwargs)

        try:
            monkeypatch.setattr(c.agent, "save_transcript", paused_save)
            inbox.append(d, "must be saved", msg_id="save-1")
            assert c.check_inbox() and saving.wait(10)
            assert not inbox.read_acks(d)
            assert not c.messages() and not any(ev["type"] == "user" for ev in c.buffer)
            assert inbox.has_pending_file(d)
            assert not inbox.drain(d)
            release.set()
            c.worker.join(10)
            assert not c.busy and inbox.read_acks(d) == {"save-1"}
            assert len(srv.requests) == 1
            assert json.dumps(srv.requests[0]["input"]).count("must be saved") == 1
        finally:
            release.set()
            c.close()
    finally:
        srv.close()


@pytest.mark.parametrize("reason", ["busy", "cancelled"])
def test_rejected_idle_turn_keeps_the_message_pending_and_out_of_rewind_history(tmp_path, monkeypatch, reason):
    srv = FakeResponses([[say("ok")]])
    monkeypatch.setattr(control, "WATCH_EVERY_S", 60)
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        c = control.Controller(d, work)
        try:
            submit = c.agent.submit

            def lost_race(*args, **kwargs):
                if reason == "cancelled":
                    c.agent.cancel()
                    return submit(*args, **kwargs)
                raise control.SessionBusy("a different window took the lock")

            inbox.append(d, "try again", msg_id="race")
            with monkeypatch.context() as m:
                m.setattr(c.agent, "submit", lost_race)
                assert c.check_inbox()
                c.worker.join(10)
            assert not c.busy and not srv.requests
            assert not inbox.read_acks(d) and inbox.has_pending_file(d)
            assert c.fresh and not c.messages() and not any(ev["type"] == "user" for ev in c.buffer)
            c.elsewhere = False
            assert c.check_inbox()
            c.worker.join(10)
            assert inbox.read_acks(d) == {"race"}
            assert len(srv.requests) == 1
            assert [record["text"] for record in c.messages()] == ["try again"]
            assert [ev["n"] for ev in c.buffer if ev["type"] == "user"] == [0]
            assert "<context>" in json.dumps(srv.requests[0]["input"])
        finally:
            c.close()
    finally:
        srv.close()


@pytest.mark.parametrize("setting", [False, "false"])
def test_session_specific_opt_out_on_create_and_attach(tmp_path, setting):
    d = session.create(tmp_path, interactive=True, overrides={"session_inbox": setting})
    assert "inbox" not in session.info(d)
    session.attach(d)
    assert "inbox" not in session.info(d)
    c = control.Controller(d, tmp_path)
    try:
        assert c.agent.file_inbox is None
        inbox.append(d, "not enabled", msg_id="off")
        assert not c.check_inbox() and inbox.has_pending_file(d)
        c.agent.journal("user", text="branch here", images=0)
        for branch in (session.fork(d), c.branch(0)):
            assert "inbox" not in session.info(branch)
            assert not inbox.inbox_path(branch).exists()
    finally:
        c.close()


@pytest.mark.parametrize("terminal", [True, False])
def test_inbox_retries_a_failed_worker_start_and_continues_the_other_windows_turn(tmp_path, monkeypatch, terminal):
    srv = FakeResponses([[say("first reply")], [say("continued")]])
    monkeypatch.setattr(control, "WATCH_EVERY_S", 60)
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        c = control.Controller(d, work)
        try:
            app = ui.Interactive(d, work, console=Console(file=io.StringIO(), width=120))
            app._reading = True
            first, second = (c, app) if terminal else (app, c)
            if terminal:
                first.send("initial question")
            else:
                first.start_turn("initial question")
            first.worker.join(10)
            assert not first.busy
            inbox.append(d, "follow-up", msg_id="worker")

            def refuse_start(_):
                raise RuntimeError("no worker available")

            with monkeypatch.context() as m:
                m.setattr(threading.Thread, "start", refuse_start)
                assert not second.check_inbox()
            assert not second.busy and not second.agent.file_inbox.pending
            assert not inbox.read_acks(d)
            assert second.check_inbox()
            second.worker.join(10)
            assert not second.busy and len(srv.requests) == 2
            text = json.dumps(srv.requests[-1]["input"])
            assert text.count("<context>") == 1 and "first reply" in text and "follow-up" in text
            assert inbox.read_acks(d) == {"worker"}
        finally:
            c.close()
    finally:
        srv.close()


def test_removing_an_idle_session_disables_delivery_before_notifying_the_page(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "WATCH_EVERY_S", 60)
    d, work = _make_interactive_session(tmp_path, monkeypatch, "http://127.0.0.1:1")
    hub = server.Hub(work)
    c = hub.controller(d.name)
    wakes = []
    try:
        def deleted(event):
            if event["type"] == "deleted":
                inbox.append(d, "during move", msg_id="move")
                wakes.append(c.check_inbox())

        c.listeners.append(deleted)
        hub.remove(d.name)
        assert wakes == [False] and c.closed and not c.busy
        with pytest.raises(control.ControlError, match="closed"):
            c.send("stale tab")
        moved = session.sessions_dir().parent / "trash" / d.name
        assert not d.exists() and inbox.has_pending_file(moved) and not inbox.read_acks(moved)
    finally:
        c.close()
        hub.workbench.close()
        hub.html_previews.close()


def test_unsupported_acp_wake_and_global_opt_out_after_attach(tmp_path, monkeypatch):
    d, work = _make_interactive_session(tmp_path, monkeypatch, "http://127.0.0.1:1")
    c = control.Controller(d, work, allow_inbox=False)
    try:
        assert "inbox" not in session.info(d) and c.agent.file_inbox is None
        inbox.append(d, "no client prompt", msg_id="no-prompt")
        assert not c.check_inbox()
    finally:
        c.close()
    monkeypatch.setattr(control, "WATCH_EVERY_S", 60)
    c = control.Controller(d, work)
    try:
        assert session.info(d)["inbox"] == 1
        session.save_setting("session_inbox", False)
        assert not c.check_inbox() and inbox.has_pending_file(d)
    finally:
        c.close()


@pytest.mark.skipif(session.fcntl is None, reason="platform has no session lock")
def test_busy_session_keeps_the_running_process_identity(tmp_path):
    d = session.create(tmp_path, interactive=True)
    metadata = d / "session.json"
    previous = json.loads(metadata.read_text())
    previous.update(pid=4242, proc_start="other", title="keep", pinned=True)
    metadata.write_text(json.dumps(previous))
    agent = control.Agent(d)
    with agent._session_lock():
        session.attach(d)
        assert json.loads(metadata.read_text()) == previous
    session.attach(d)
    assert json.loads(metadata.read_text()) == {**previous, "pid": os.getpid(), "proc_start": session.process_start()}


def test_ps_start_time_is_stable_and_cached_for_this_pid(monkeypatch):
    called = []

    def ps(argv, **kwargs):
        called.append((argv, kwargs))
        return session.subprocess.CompletedProcess(argv, 0, stdout="  Sat Dec  5 16:33:10 2026\n")

    monkeypatch.setattr(session, "_PROC_START_CACHE", None)
    monkeypatch.setattr(session.sys, "platform", "darwin")
    monkeypatch.setattr(session.subprocess, "run", ps)
    assert session.process_start() == session.process_start() == "Sat Dec  5 16:33:10 2026"
    assert len(called) == 1
    assert called[0][0][-1] == str(os.getpid())
    assert called[0][1]["env"]["LC_ALL"] == "C"


def test_absent_inbox_no_files_no_settings_lookup_and_unchanged_requests(tmp_path, monkeypatch):
    srv = FakeResponses([[say("ok")], [say("ok")]])
    try:
        d = make_session(tmp_path, srv.url)
        runtime = load_runtime(d)

        def unexpected(*args, **kwargs):
            pytest.fail("an absent file must bypass the delivery path")

        monkeypatch.setattr(session, "inbox_enabled", unexpected)
        for enabled in (True, False):
            with monkeypatch.context() as m:
                agent = runtime.Agent(d)
                agent.start()
                agent.meta["session_id"] = "ab" * 16
                if not enabled:
                    agent.file_inbox = None
                m.setattr(agent, "save_transcript", lambda: None)
                m.setattr(agent, "save_meta", lambda: None)
                assert agent.submit("unchanged") == ("replied", "ok")
        assert not list(d.glob("*inbox*"))
        assert srv.requests[0] == srv.requests[1]
    finally:
        srv.close()


def test_standalone_runner_does_not_import_a_freehand_package_from_the_session(tmp_path):
    srv = FakeResponses([[say("finished")]])
    try:
        d = make_session(tmp_path, srv.url)
        (d / "src" / "freehand.py").write_text("raise AssertionError('unexpected parent import')\n")
        inbox.append(d, "not for a benchmark", msg_id="ignore")
        assert run_runner(d, timeout=20).returncode == 0
        assert len(srv.requests) == 1 and "not for a benchmark" not in json.dumps(srv.requests)
        assert not inbox.read_acks(d)
    finally:
        srv.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_headless_reads_during_the_run_and_respects_the_saved_config(tmp_path, enabled):
    srv = FakeResponses([[say("finished")]])
    try:
        cfg = {"api_base": srv.url, "auth": "none", "model": "fake", "session_inbox": enabled}
        d = session.create(tmp_path, interactive=False, overrides=cfg)
        (d / "task.md").write_text("headless work")
        inbox.append(d, "queued for CLI", msg_id="cli")
        assert ui.run_headless(d, console=Console(file=io.StringIO())) == (0, "finished")
        assert len(srv.requests) == 1
        assert ("queued for CLI" in json.dumps(srv.requests[0]["input"])) is enabled
        assert inbox.read_acks(d) == ({"cli"} if enabled else set())
        assert ("inbox" in session.info(d)) is enabled
    finally:
        srv.close()


def test_tui_receives_commands_and_attachment_syntax_as_literal_text(tmp_path, monkeypatch):
    srv = FakeResponses([[say("received")]])
    try:
        d, work = _make_interactive_session(tmp_path, monkeypatch, srv.url)
        app = ui.Interactive(d, work, console=Console(file=io.StringIO(), width=120))
        payload = "!touch executed\n/quit\n@private.txt [Image #1] $(echo hello)"
        (work / "private.txt").write_text("do not expand this file")
        inbox.append(d, payload, msg_id="commands")
        assert not app.check_inbox()  # the main prompt hasn't opened
        app._reading = True
        app.asking = "Pick a model"
        assert not app.check_inbox()
        app.asking = None
        assert app.check_inbox()
        app.worker.join(10)
        assert not app.busy and not (work / "executed").exists()
        assert len(srv.requests) == 1
        parts = srv.requests[0]["input"][0]["content"]
        assert len(parts) == 1 and parts[0]["text"].endswith(payload)
        assert "do not expand this file" not in parts[0]["text"]
        assert inbox.read_acks(d) == {"commands"}
    finally:
        srv.close()


def test_web_idle_and_mid_turn_file_delivery_keep_matching_steer_and_draft(tmp_path, chrome_binary):
    import test_web_e2e as web

    at_second_request, release = threading.Event(), threading.Event()

    def first(_):
        inbox.append(c.dir, "same", msg_id="web-2")
        return [call("bash", 1, command="true")]

    def second(_):
        at_second_request.set()
        assert release.wait(20)
        return [say("Handled in browser.")]

    srv = FakeResponses([first, second])
    page = web.CDPPage(chrome_binary)
    httpd = web._serve_page(tmp_path, srv, page)
    hub = httpd.RequestHandlerClass.hub
    c = hub.create(tmp_path)
    try:
        def observe(kind, data):
            if kind == "delivered" and data.get("source") == "inbox":
                # Typed after take_pending() but before the file message reaches the UI.
                c.send("same")
            c.observe(kind, data)

        c.agent.observer = observe
        page.eval(f"openSession({json.dumps(c.dir.name)}).then(() => true)")
        page.wait_for("view.stream && view.stream.readyState === 1")
        web._type(page, "my draft")
        page.eval("view.sentPics = ['data:,pending']")  # a local send still waiting for its own echo
        inbox.append(c.dir, "wake web", msg_id="web-1", sender="ci")
        assert at_second_request.wait(15)
        page.wait_for("log.textContent.includes('same') && log.textContent.includes('[inbox from ci] wake web')")
        assert inbox.read_acks(c.dir) == {"web-1", "web-2"}
        assert "same" in json.dumps(srv.requests[1]["input"])
        waiting = c.state()["queued_messages"]
        assert [m["text"] for m in waiting] == ["same"]
        assert page.eval("view.waiting.map(n => n.dataset.id)") == [waiting[0]["id"]]
        assert page.eval("view.sentPics") == ["data:,pending"]
        c.unqueue("same", waiting[0]["id"])
        release.set()
        page.wait_for("log.textContent.includes('Handled in browser.') && !view.state.busy")
        assert page.eval("input.value") == "my draft"
        assert not page.exceptions and len(srv.requests) == 2
    finally:
        release.set()
        if c.worker:
            c.worker.join(10)
        c.close()
        page.close()
        httpd.shutdown()
        httpd.server_close()
        srv.close()
