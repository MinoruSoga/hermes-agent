"""Security contract for the file-backed write-approval pending store.

All fixtures are temporary.  These tests must never inspect or modify a real
``HERMES_HOME/pending`` tree.
"""

from __future__ import annotations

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
    home.mkdir(mode=0o755)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _fix_pending_id(monkeypatch: pytest.MonkeyPatch, wa, value: str) -> None:
    monkeypatch.setattr(wa.uuid, "uuid4", lambda: SimpleNamespace(hex=value))


def test_generic_pending_store_rejects_subsystem_traversal_before_creation(
    tmp_path: Path,
) -> None:
    home = tmp_path / "hermes-home"

    with pytest.raises(ValueError, match="subsystem"):
        pending_store.atomic_write_pending_file(
            home,
            "../escape",
            "bad0cafe",
            "{}",
        )

    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("subsystem", ["memory", "skills"])
def test_stage_write_creates_private_pending_tree_independent_of_umask(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    subsystem: str,
) -> None:
    from tools import write_approval as wa

    _fix_pending_id(monkeypatch, wa, "a1b2c3d4")
    previous_umask = os.umask(0)
    try:
        record = wa.stage_write(
            subsystem,
            {"action": "add", "content": "temporary fixture only"},
            summary="temporary fixture",
            origin="foreground",
        )
    finally:
        os.umask(previous_umask)

    pending_dir = hermes_home / "pending"
    subsystem_dir = pending_dir / subsystem
    record_path = subsystem_dir / f"{record['id']}.json"

    assert stat.S_IMODE(pending_dir.lstat().st_mode) == 0o700
    assert stat.S_IMODE(subsystem_dir.lstat().st_mode) == 0o700
    record_stat = record_path.lstat()
    assert stat.S_ISREG(record_stat.st_mode)
    assert not stat.S_ISLNK(record_stat.st_mode)
    assert record_stat.st_nlink == 1
    assert stat.S_IMODE(record_stat.st_mode) == 0o600


def test_stage_write_repairs_owned_directory_modes_and_replaces_privately(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools import write_approval as wa

    pending_dir = hermes_home / "pending"
    subsystem_dir = pending_dir / "memory"
    pending_dir.mkdir(mode=0o777)
    subsystem_dir.mkdir(mode=0o777)
    pending_dir.chmod(0o777)
    subsystem_dir.chmod(0o777)

    _fix_pending_id(monkeypatch, wa, "decafbad")
    target = subsystem_dir / "decafbad.json"
    target.write_text('{"old": true}', encoding="utf-8")
    target.chmod(0o644)

    real_replace = pending_store.os.replace
    replacement_source_modes: list[int] = []

    def checked_replace(src, dst, *args, **kwargs):
        src_dir_fd = kwargs.get("src_dir_fd")
        if src_dir_fd is None:
            source_stat = os.lstat(src)
        else:
            source_stat = os.stat(src, dir_fd=src_dir_fd, follow_symlinks=False)
        replacement_source_modes.append(stat.S_IMODE(source_stat.st_mode))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(pending_store.os, "replace", checked_replace)
    previous_umask = os.umask(0)
    try:
        wa.stage_write(
            "memory",
            {"action": "add", "content": "replacement fixture"},
            summary="replacement fixture",
            origin="foreground",
        )
    finally:
        os.umask(previous_umask)

    assert replacement_source_modes == [0o600]
    assert stat.S_IMODE(pending_dir.lstat().st_mode) == 0o700
    assert stat.S_IMODE(subsystem_dir.lstat().st_mode) == 0o700
    assert stat.S_IMODE(target.lstat().st_mode) == 0o600
    assert target.lstat().st_nlink == 1


@pytest.mark.parametrize("unsafe_level", ["pending", "subsystem"])
def test_stage_write_refuses_symlinked_pending_directories(
    hermes_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unsafe_level: str,
) -> None:
    from tools import write_approval as wa

    escape = tmp_path / f"escape-{unsafe_level}"
    escape.mkdir()
    pending_dir = hermes_home / "pending"
    if unsafe_level == "pending":
        pending_dir.symlink_to(escape, target_is_directory=True)
    else:
        pending_dir.mkdir()
        (pending_dir / "memory").symlink_to(escape, target_is_directory=True)

    _fix_pending_id(monkeypatch, wa, "bad0cafe")
    wa.stage_write(
        "memory",
        {"action": "add", "content": "must not escape"},
        summary="must not escape",
        origin="foreground",
    )

    assert list(escape.iterdir()) == []


@pytest.mark.parametrize("unsafe_level", ["pending", "subsystem"])
def test_stage_write_refuses_non_directory_pending_components(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    unsafe_level: str,
) -> None:
    from tools import write_approval as wa

    pending_dir = hermes_home / "pending"
    if unsafe_level == "pending":
        pending_dir.write_text("not a directory", encoding="utf-8")
    else:
        pending_dir.mkdir()
        (pending_dir / "memory").write_text("not a directory", encoding="utf-8")

    _fix_pending_id(monkeypatch, wa, "bad0cafe")
    wa.stage_write(
        "memory",
        {"action": "add", "content": "must not be written"},
        summary="must not be written",
        origin="foreground",
    )

    if pending_dir.is_dir():
        assert not (pending_dir / "memory" / "bad0cafe.json").exists()


@pytest.mark.parametrize("foreign_level", ["pending", "subsystem"])
def test_stage_write_refuses_foreign_owned_pending_directories(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    foreign_level: str,
) -> None:
    """Simulate a foreign directory uid without requiring root privileges."""
    from tools import write_approval as wa

    pending_dir = hermes_home / "pending"
    subsystem_dir = pending_dir / "memory"
    subsystem_dir.mkdir(parents=True)
    foreign_inode = (
        pending_dir.lstat().st_ino
        if foreign_level == "pending"
        else subsystem_dir.lstat().st_ino
    )
    original_owner_check = pending_store._is_current_user_owned

    def simulated_owner_check(entry_stat) -> bool:
        if entry_stat.st_ino == foreign_inode:
            return False
        return original_owner_check(entry_stat)

    monkeypatch.setattr(
        pending_store,
        "_is_current_user_owned",
        simulated_owner_check,
        raising=False,
    )
    _fix_pending_id(monkeypatch, wa, "bad0cafe")
    wa.stage_write(
        "memory",
        {"action": "add", "content": "must not enter foreign directory"},
        summary="must not enter foreign directory",
        origin="foreground",
    )

    assert not (subsystem_dir / "bad0cafe.json").exists()


@pytest.mark.parametrize("destination_kind", ["symlink", "hardlink", "directory"])
def test_stage_write_refuses_unsafe_existing_record_destinations(
    hermes_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    destination_kind: str,
) -> None:
    from tools import write_approval as wa

    pending_dir = hermes_home / "pending"
    subsystem_dir = pending_dir / "memory"
    subsystem_dir.mkdir(parents=True)
    target = subsystem_dir / "feedface.json"
    outside = tmp_path / f"outside-{destination_kind}.json"
    outside.write_text("outside must remain unchanged", encoding="utf-8")

    if destination_kind == "symlink":
        target.symlink_to(outside)
    elif destination_kind == "hardlink":
        os.link(outside, target)
    else:
        target.mkdir()

    _fix_pending_id(monkeypatch, wa, "feedface")
    wa.stage_write(
        "memory",
        {"action": "add", "content": "must not replace unsafe destination"},
        summary="must not replace unsafe destination",
        origin="foreground",
    )

    assert outside.read_text(encoding="utf-8") == "outside must remain unchanged"
    if destination_kind == "symlink":
        assert target.is_symlink()
    elif destination_kind == "hardlink":
        assert target.lstat().st_ino == outside.lstat().st_ino
        assert target.lstat().st_nlink == 2
    else:
        assert target.is_dir()


def test_stage_write_refuses_foreign_owned_existing_record(
    hermes_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate a foreign uid at the stat boundary without requiring root."""
    from tools import write_approval as wa

    subsystem_dir = hermes_home / "pending" / "memory"
    subsystem_dir.mkdir(parents=True)
    target = subsystem_dir / "f00dbabe.json"
    original = b'{"owner": "foreign fixture"}'
    target.write_bytes(original)
    target_inode = target.lstat().st_ino

    original_owner_check = pending_store._is_current_user_owned

    def simulated_owner_check(entry_stat) -> bool:
        if entry_stat.st_ino == target_inode:
            return False
        return original_owner_check(entry_stat)

    monkeypatch.setattr(
        pending_store,
        "_is_current_user_owned",
        simulated_owner_check,
        raising=False,
    )
    _fix_pending_id(monkeypatch, wa, "f00dbabe")
    wa.stage_write(
        "memory",
        {"action": "add", "content": "must not replace foreign file"},
        summary="must not replace foreign file",
        origin="foreground",
    )

    assert target.read_bytes() == original
