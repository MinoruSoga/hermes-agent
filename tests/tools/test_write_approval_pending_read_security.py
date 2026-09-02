"""Fail-closed read/delete contracts for write-approval pending records.

Every path below lives under pytest's temporary directory.  The real Hermes
pending store is never read or modified.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import pending_store


pytestmark = pytest.mark.skipif(
    os.name != "posix",
    reason="POSIX owner and mode guarantees are not represented by Windows ACLs",
)


@pytest.fixture
def hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "hermes-home"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _stage_memory_record(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pending_id: str = "cab005e5",
):
    from tools import write_approval as wa

    monkeypatch.setattr(
        wa.uuid,
        "uuid4",
        lambda: SimpleNamespace(hex=pending_id),
    )
    record = wa.stage_write(
        "memory",
        {"action": "add", "target": "user", "content": "temporary fact"},
        summary="temporary fact",
        origin="foreground",
    )
    record_path = hermes_home / "pending" / "memory" / f"{pending_id}.json"
    return wa, record, record_path


def _entry_exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _corrupt_record(
    wa,
    record_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    original = record_path.read_bytes()
    if kind in {"symlink", "hardlink"}:
        outside = tmp_path / f"legacy-{kind}.json"
        outside.write_bytes(original)
        outside.chmod(0o600)
        record_path.unlink()
        if kind == "symlink":
            record_path.symlink_to(outside)
        else:
            os.link(outside, record_path)
        return
    if kind == "wrong_mode":
        record_path.chmod(0o640)
        return
    if kind == "wrong_type":
        record_path.unlink()
        record_path.mkdir(mode=0o700)
        return
    if kind == "foreign_owner":
        record_inode = record_path.lstat().st_ino
        real_owner_check = pending_store._is_current_user_owned

        def simulated_owner_check(entry_stat) -> bool:
            if entry_stat.st_ino == record_inode:
                return False
            return real_owner_check(entry_stat)

        monkeypatch.setattr(
            pending_store,
            "_is_current_user_owned",
            simulated_owner_check,
        )
        return
    raise AssertionError(f"unknown corruption kind: {kind}")


def test_safe_private_record_supports_list_get_count_and_discard(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)

    listed = wa.list_pending("memory")
    fetched = wa.get_pending("memory", record["id"])

    assert [item["id"] for item in listed] == [record["id"]]
    assert fetched == record
    assert wa.pending_count("memory") == 1
    assert wa.discard_pending("memory", record["id"]) is True
    assert wa.pending_count("memory") == 0
    assert not _entry_exists(record_path)
    assert list(record_path.parent.iterdir()) == []


@pytest.mark.parametrize(
    "kind",
    ["symlink", "hardlink", "wrong_mode", "wrong_type", "foreign_owner"],
)
def test_pending_crud_rejects_unsafe_record_entries(
    hermes_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    _corrupt_record(wa, record_path, tmp_path, monkeypatch, kind)

    assert wa.list_pending("memory") == []
    assert wa.get_pending("memory", record["id"]) is None
    assert wa.pending_count("memory") == 0
    assert wa.discard_pending("memory", record["id"]) is False
    assert _entry_exists(record_path)


@pytest.mark.parametrize(
    ("level", "kind"),
    [
        ("pending", "symlink"),
        ("subsystem", "symlink"),
        ("pending", "wrong_mode"),
        ("subsystem", "wrong_mode"),
        ("pending", "wrong_type"),
        ("subsystem", "wrong_type"),
        ("pending", "foreign_owner"),
        ("subsystem", "foreign_owner"),
    ],
)
def test_pending_crud_and_commands_reject_unsafe_directories(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    level: str,
    kind: str,
) -> None:
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import MemoryStore

    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    pending_dir = hermes_home / "pending"
    subsystem_dir = pending_dir / "memory"
    unsafe_path = pending_dir if level == "pending" else subsystem_dir

    if kind in {"symlink", "wrong_type"}:
        backup = unsafe_path.with_name(f"{unsafe_path.name}-safe-backup")
        unsafe_path.rename(backup)
        if kind == "symlink":
            unsafe_path.symlink_to(backup, target_is_directory=True)
        else:
            unsafe_path.write_text("not a directory", encoding="utf-8")
    elif kind == "wrong_mode":
        unsafe_path.chmod(0o755)
    else:
        unsafe_inode = unsafe_path.lstat().st_ino
        real_owner_check = pending_store._is_current_user_owned

        def simulated_owner_check(entry_stat) -> bool:
            if entry_stat.st_ino == unsafe_inode:
                return False
            return real_owner_check(entry_stat)

        monkeypatch.setattr(
            pending_store,
            "_is_current_user_owned",
            simulated_owner_check,
        )

    store = MemoryStore()
    store.load_from_disk()
    assert wa.list_pending("memory") == []
    assert wa.get_pending("memory", record["id"]) is None
    assert wa.pending_count("memory") == 0
    assert wa.discard_pending("memory", record["id"]) is False
    assert "No pending" in handle_pending_subcommand(
        "memory", ["approve", record["id"]], memory_store=store
    )
    assert "No pending" in handle_pending_subcommand(
        "memory", ["reject", record["id"]], memory_store=store
    )
    assert store.user_entries == []
    assert record_path.name == f"{record['id']}.json"


@pytest.mark.parametrize(
    "kind",
    ["symlink", "hardlink", "wrong_mode", "wrong_type", "foreign_owner"],
)
@pytest.mark.parametrize("operation", ["approve", "reject"])
def test_pending_commands_reject_unsafe_record_entries(
    hermes_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    operation: str,
) -> None:
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import MemoryStore

    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    _corrupt_record(wa, record_path, tmp_path, monkeypatch, kind)
    store = MemoryStore()
    store.load_from_disk()

    output = handle_pending_subcommand(
        "memory",
        [operation, record["id"]],
        memory_store=store,
    )

    assert "No pending" in output
    assert store.user_entries == []
    assert _entry_exists(record_path)


@pytest.mark.parametrize("operation", ["approve", "reject"])
def test_all_commands_skip_unsafe_records(
    hermes_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.memory_tool import MemoryStore

    wa, _record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    _corrupt_record(wa, record_path, tmp_path, monkeypatch, "wrong_mode")
    store = MemoryStore()
    store.load_from_disk()

    output = handle_pending_subcommand(
        "memory",
        [operation, "all"],
        memory_store=store,
    )

    if operation == "approve":
        assert "No pending" in output
    else:
        assert "Rejected 0" in output
    assert store.user_entries == []
    assert _entry_exists(record_path)


def test_discard_quarantines_identity_before_unlink(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new record appearing at the public name during deletion survives."""
    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    subsystem_dir = record_path.parent
    attacker = subsystem_dir / "attacker-replacement.tmp"
    attacker_bytes = b"attacker replacement must not be unlinked"
    attacker.write_bytes(attacker_bytes)
    attacker.chmod(0o600)
    saved_original = subsystem_dir / "saved-original.tmp"

    real_unlink = pending_store.os.unlink
    real_rename = pending_store.os.rename
    triggered = False

    def swap_before_unlink(path, *args, **kwargs):
        nonlocal triggered
        directory_fd = kwargs.get("dir_fd")
        if not triggered:
            if directory_fd is None:
                if _entry_exists(record_path):
                    real_rename(record_path, saved_original)
                real_rename(attacker, record_path)
            else:
                try:
                    os.stat(
                        record_path.name, dir_fd=directory_fd, follow_symlinks=False
                    )
                except FileNotFoundError:
                    pass
                else:
                    real_rename(
                        record_path.name,
                        saved_original.name,
                        src_dir_fd=directory_fd,
                        dst_dir_fd=directory_fd,
                    )
                real_rename(
                    attacker.name,
                    record_path.name,
                    src_dir_fd=directory_fd,
                    dst_dir_fd=directory_fd,
                )
            triggered = True
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(pending_store.os, "unlink", swap_before_unlink)

    assert wa.discard_pending("memory", record["id"]) is True
    assert triggered is True
    assert record_path.read_bytes() == attacker_bytes


def _replacement_record(record: dict) -> dict:
    return {
        **record,
        "summary": "replacement record",
        "payload": {
            "action": "add",
            "target": "user",
            "content": "replacement fact",
        },
    }


def _write_private_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    path.chmod(0o600)


def test_discard_restores_public_record_swapped_before_quarantine(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mismatching quarantined inode returns to an absent public ID."""
    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    replacement_path = record_path.with_name("replacement-before-rename.tmp")
    _write_private_json(replacement_path, _replacement_record(record))
    real_rename = pending_store.os.rename
    swapped = False

    def swap_then_quarantine(source, destination, *args, **kwargs):
        nonlocal swapped
        directory_fd = kwargs.get("src_dir_fd")
        if not swapped and str(destination).startswith(".discard-"):
            if directory_fd is None:
                os.replace(replacement_path, record_path)
            else:
                os.replace(
                    replacement_path.name,
                    record_path.name,
                    src_dir_fd=directory_fd,
                    dst_dir_fd=directory_fd,
                )
            swapped = True
        return real_rename(source, destination, *args, **kwargs)

    monkeypatch.setattr(pending_store.os, "rename", swap_then_quarantine)

    assert wa.discard_pending("memory", record["id"]) is False
    restored = wa.get_pending("memory", record["id"])
    assert restored is not None
    assert restored["summary"] == "replacement record"
    assert list(record_path.parent.glob(".discard-*")) == []


def test_discard_preserves_public_and_recovery_when_rollback_name_is_occupied(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No-overwrite rollback retains both records when public ID is reoccupied."""
    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    replacement_path = record_path.with_name("replacement-before-rename.tmp")
    _write_private_json(replacement_path, _replacement_record(record))
    concurrent_value = {
        **_replacement_record(record),
        "summary": "concurrent public record",
    }
    concurrent_path = record_path.with_name("concurrent-public.tmp")
    _write_private_json(concurrent_path, concurrent_value)
    real_rename = pending_store.os.rename
    swapped = False

    def swap_quarantine_then_reoccupy(source, destination, *args, **kwargs):
        nonlocal swapped
        directory_fd = kwargs.get("src_dir_fd")
        if swapped or not str(destination).startswith(".discard-"):
            return real_rename(source, destination, *args, **kwargs)
        if directory_fd is None:
            os.replace(replacement_path, record_path)
            result = real_rename(source, destination, *args, **kwargs)
            os.replace(concurrent_path, record_path)
        else:
            os.replace(
                replacement_path.name,
                record_path.name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
            result = real_rename(source, destination, *args, **kwargs)
            os.replace(
                concurrent_path.name,
                record_path.name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
        swapped = True
        return result

    monkeypatch.setattr(
        pending_store.os,
        "rename",
        swap_quarantine_then_reoccupy,
    )
    caplog.set_level("ERROR", logger="tools.pending_store")

    assert wa.discard_pending("memory", record["id"]) is False
    public = wa.get_pending("memory", record["id"])
    assert public is not None
    assert public["summary"] == "concurrent public record"
    recovery = list(record_path.parent.glob(".discard-*"))
    assert len(recovery) == 1
    recovery_stat = recovery[0].lstat()
    assert stat.S_ISREG(recovery_stat.st_mode)
    assert stat.S_IMODE(recovery_stat.st_mode) == 0o600
    assert recovery_stat.st_nlink == 1
    assert json.loads(recovery[0].read_text(encoding="utf-8"))["summary"] == (
        "replacement record"
    )
    assert "recovery" in caplog.text.lower()


def test_approve_does_not_discard_record_replaced_after_secure_read(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools import memory_tool as memory_module
    from tools.memory_tool import MemoryStore

    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    replacement_path = record_path.with_name("replacement.tmp")
    _write_private_json(replacement_path, _replacement_record(record))
    real_apply = memory_module.apply_memory_pending

    def apply_then_replace(payload, store):
        result = real_apply(payload, store)
        os.replace(replacement_path, record_path)
        return result

    monkeypatch.setattr(memory_module, "apply_memory_pending", apply_then_replace)
    store = MemoryStore()
    store.load_from_disk()

    output = handle_pending_subcommand(
        "memory", ["approve", record["id"]], memory_store=store
    )

    assert "Approved 1" in output
    assert store.user_entries == ["temporary fact"]
    replacement = wa.get_pending("memory", record["id"])
    assert replacement is not None
    assert replacement["summary"] == "replacement record"


def test_reject_does_not_discard_record_replaced_after_secure_read(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    wa, record, record_path = _stage_memory_record(hermes_home, monkeypatch)
    replacement_path = record_path.with_name("replacement.tmp")
    _write_private_json(replacement_path, _replacement_record(record))
    real_discard = wa.discard_pending
    swapped = False

    def replace_then_discard(subsystem, pending_id, **kwargs):
        nonlocal swapped
        if not swapped:
            os.replace(replacement_path, record_path)
            swapped = True
        return real_discard(subsystem, pending_id, **kwargs)

    monkeypatch.setattr(wa, "discard_pending", replace_then_discard)

    output = handle_pending_subcommand("memory", ["reject", record["id"]])

    assert "replacement retained" in output
    replacement = wa.get_pending("memory", record["id"])
    assert replacement is not None
    assert replacement["summary"] == "replacement record"
