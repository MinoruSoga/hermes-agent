"""Secure filesystem primitives for file-backed pending records.

The caller owns record serialization and domain validation.  This module owns
the filesystem boundary: private directories, no-follow reads, inode-bound
deletion, and owner-only atomic replacement.
"""

from __future__ import annotations

import logging
import os
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)

DIRECTORY_MODE = 0o700
FILE_MODE = 0o600


@dataclass(frozen=True)
class PendingFile:
    """Validated text and inode identity for one pending record."""

    pending_id: str
    text: str
    identity: tuple[int, int]


def _is_current_user_owned(entry_stat: os.stat_result) -> bool:
    """Check POSIX ownership; Windows ownership is ACL-based."""
    if os.name != "posix":
        return True
    get_effective_uid = getattr(os, "geteuid", None)
    return get_effective_uid is not None and entry_stat.st_uid == get_effective_uid()


def _validate_directory(
    entry_stat: os.stat_result,
    label: str,
    *,
    require_private_mode: bool,
) -> None:
    if not stat.S_ISDIR(entry_stat.st_mode):
        raise OSError(f"Unsafe pending {label}: expected a real directory")
    if not _is_current_user_owned(entry_stat):
        raise PermissionError(f"Unsafe pending {label}: foreign owner")
    if (
        require_private_mode
        and os.name == "posix"
        and stat.S_IMODE(entry_stat.st_mode) != DIRECTORY_MODE
    ):
        raise PermissionError(f"Unsafe pending {label}: mode is not 0700")


def _validate_record(
    entry_stat: os.stat_result,
    *,
    require_private_mode: bool,
) -> None:
    if not stat.S_ISREG(entry_stat.st_mode):
        raise OSError("Unsafe pending record: expected a regular non-symlink file")
    if entry_stat.st_nlink != 1:
        raise OSError("Unsafe pending record: hard-linked file")
    if not _is_current_user_owned(entry_stat):
        raise PermissionError("Unsafe pending record: foreign owner")
    if (
        require_private_mode
        and os.name == "posix"
        and stat.S_IMODE(entry_stat.st_mode) != FILE_MODE
    ):
        raise PermissionError("Unsafe pending record: mode is not 0600")


def _validate_subsystem(subsystem: str) -> None:
    if (
        not isinstance(subsystem, str)
        or not subsystem
        or Path(subsystem).name != subsystem
        or subsystem in {".", ".."}
    ):
        raise ValueError("Invalid pending subsystem")


def _record_name(pending_id: str) -> str:
    if not isinstance(pending_id, str) or len(pending_id) != 8:
        raise ValueError("Invalid pending id")
    if any(char not in "0123456789abcdef" for char in pending_id):
        raise ValueError("Invalid pending id")
    return f"{pending_id}.json"


def _directory_flags(*, no_follow: bool) -> int:
    flags = os.O_RDONLY
    flags |= getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    if no_follow:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    return flags


def _record_flags() -> int:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    return flags


def _open_child_directory(
    parent_fd: int,
    name: str,
    *,
    create: bool,
    repair_mode: bool,
) -> Optional[int]:
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if not create:
            return None
        try:
            os.mkdir(name, DIRECTORY_MODE, dir_fd=parent_fd)
        except FileExistsError:
            pass
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)

    _validate_directory(before, name, require_private_mode=not repair_mode)
    child_fd = os.open(name, _directory_flags(no_follow=True), dir_fd=parent_fd)
    try:
        opened = os.fstat(child_fd)
        _validate_directory(opened, name, require_private_mode=not repair_mode)
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise OSError(f"Unsafe pending {name}: changed while opening")
        if repair_mode:
            os.fchmod(child_fd, DIRECTORY_MODE)
        _validate_directory(
            os.fstat(child_fd),
            name,
            require_private_mode=True,
        )
        return child_fd
    except BaseException:
        os.close(child_fd)
        raise


def _open_posix_directory(
    home: Path,
    subsystem: str,
    *,
    create: bool,
    repair_mode: bool,
) -> Optional[int]:
    _validate_subsystem(subsystem)
    if create:
        home.mkdir(parents=True, exist_ok=True)
    try:
        home_fd = os.open(home, _directory_flags(no_follow=False))
    except FileNotFoundError:
        return None
    try:
        if not stat.S_ISDIR(os.fstat(home_fd).st_mode):
            raise OSError("HERMES_HOME is not a directory")
        pending_fd = _open_child_directory(
            home_fd,
            "pending",
            create=create,
            repair_mode=repair_mode,
        )
        if pending_fd is None:
            return None
        try:
            return _open_child_directory(
                pending_fd,
                subsystem,
                create=create,
                repair_mode=repair_mode,
            )
        finally:
            os.close(pending_fd)
    finally:
        os.close(home_fd)


def _open_portable_directory(home: Path, subsystem: str) -> Optional[Path]:
    _validate_subsystem(subsystem)
    pending_root = home / "pending"
    subsystem_dir = pending_root / subsystem
    try:
        _validate_directory(pending_root.lstat(), "pending", require_private_mode=True)
        _validate_directory(subsystem_dir.lstat(), subsystem, require_private_mode=True)
    except FileNotFoundError:
        return None
    return subsystem_dir


def _open_directory(
    home: Path,
    subsystem: str,
    *,
    create: bool = False,
    repair_mode: bool = False,
) -> Optional[int | Path]:
    _validate_subsystem(subsystem)
    if os.name == "posix":
        return _open_posix_directory(
            home,
            subsystem,
            create=create,
            repair_mode=repair_mode,
        )
    if create:
        pending_root = home / "pending"
        subsystem_dir = pending_root / subsystem
        pending_root.mkdir(parents=True, exist_ok=True)
        _validate_directory(pending_root.lstat(), "pending", require_private_mode=False)
        os.chmod(pending_root, DIRECTORY_MODE)
        subsystem_dir.mkdir(exist_ok=True)
        _validate_directory(
            subsystem_dir.lstat(), subsystem, require_private_mode=False
        )
        os.chmod(subsystem_dir, DIRECTORY_MODE)
    return _open_portable_directory(home, subsystem)


def _open_record_at(directory_fd: int, name: str) -> tuple[int, os.stat_result]:
    before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    _validate_record(before, require_private_mode=True)
    record_fd = os.open(name, _record_flags(), dir_fd=directory_fd)
    try:
        opened = os.fstat(record_fd)
        _validate_record(opened, require_private_mode=True)
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise OSError("Pending record changed while opening")
        return record_fd, opened
    except BaseException:
        os.close(record_fd)
        raise


def _open_record_path(path: Path) -> tuple[int, os.stat_result]:
    before = path.lstat()
    _validate_record(before, require_private_mode=True)
    record_fd = os.open(path, _record_flags())
    try:
        opened = os.fstat(record_fd)
        _validate_record(opened, require_private_mode=True)
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise OSError("Pending record changed while opening")
        return record_fd, opened
    except BaseException:
        os.close(record_fd)
        raise


def _open_record(
    directory: int | Path,
    pending_id: str,
) -> tuple[int, os.stat_result]:
    name = _record_name(pending_id)
    if isinstance(directory, int):
        return _open_record_at(directory, name)
    return _open_record_path(directory / name)


def _read_record(directory: int | Path, pending_id: str) -> PendingFile:
    record_fd, opened = _open_record(directory, pending_id)
    with os.fdopen(record_fd, "r", encoding="utf-8") as handle:
        text = handle.read()
    return PendingFile(
        pending_id=pending_id,
        text=text,
        identity=(opened.st_dev, opened.st_ino),
    )


def _close_directory(directory: int | Path) -> None:
    if isinstance(directory, int):
        os.close(directory)


def list_pending_files(home: Path, subsystem: str) -> list[PendingFile]:
    """List safe records; unsafe individual entries are skipped."""
    directory = _open_directory(home, subsystem)
    if directory is None:
        return []
    records: list[PendingFile] = []
    try:
        for name in os.listdir(directory):
            if not isinstance(name, str) or not name.endswith(".json"):
                continue
            try:
                records.append(_read_record(directory, name[:-5]))
            except Exception as exc:
                logger.warning(
                    "Skipping unsafe pending record %s/%s: %s",
                    subsystem,
                    name,
                    exc,
                )
    finally:
        _close_directory(directory)
    return records


def read_pending_file(
    home: Path,
    subsystem: str,
    pending_id: str,
) -> Optional[PendingFile]:
    """Read one safe record, returning None when it does not exist."""
    directory = _open_directory(home, subsystem)
    if directory is None:
        return None
    try:
        return _read_record(directory, pending_id)
    except FileNotFoundError:
        return None
    finally:
        _close_directory(directory)


def _write_text_fd(fd: int, text: str) -> None:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _write_posix(
    directory_fd: int,
    pending_id: str,
    text: str,
) -> None:
    target_name = _record_name(pending_id)
    temp_name = f".{pending_id}.{secrets.token_hex(8)}.tmp"
    create_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    create_flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    temp_exists = False
    try:
        temp_fd = os.open(temp_name, create_flags, FILE_MODE, dir_fd=directory_fd)
        temp_exists = True
        try:
            os.fchmod(temp_fd, FILE_MODE)
            staged = os.fstat(temp_fd)
            _validate_record(staged, require_private_mode=True)
            identity = (staged.st_dev, staged.st_ino)
            owned_fd, temp_fd = temp_fd, -1
            _write_text_fd(owned_fd, text)
        finally:
            if temp_fd >= 0:
                os.close(temp_fd)
        try:
            existing = os.stat(target_name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            _validate_record(existing, require_private_mode=False)
        os.replace(
            temp_name,
            target_name,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
        temp_exists = False
        final = os.stat(target_name, dir_fd=directory_fd, follow_symlinks=False)
        _validate_record(final, require_private_mode=True)
        if (final.st_dev, final.st_ino) != identity:
            raise OSError("Pending record changed during atomic replacement")
        os.fsync(directory_fd)
    finally:
        if temp_exists:
            try:
                os.unlink(temp_name, dir_fd=directory_fd)
            except OSError:
                pass


def _write_portable(directory: Path, pending_id: str, text: str) -> None:
    target = directory / _record_name(pending_id)
    try:
        existing = target.lstat()
    except FileNotFoundError:
        pass
    else:
        _validate_record(existing, require_private_mode=False)
    temp = directory / f".{pending_id}.{secrets.token_hex(8)}.tmp"
    create_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    create_flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    temp_exists = False
    try:
        temp_fd = os.open(temp, create_flags, FILE_MODE)
        temp_exists = True
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(temp_fd, FILE_MODE)
            _validate_record(os.fstat(temp_fd), require_private_mode=True)
            owned_fd, temp_fd = temp_fd, -1
            _write_text_fd(owned_fd, text)
        finally:
            if temp_fd >= 0:
                os.close(temp_fd)
        os.replace(temp, target)
        temp_exists = False
        os.chmod(target, FILE_MODE)
        _validate_record(target.lstat(), require_private_mode=True)
    finally:
        if temp_exists:
            try:
                os.unlink(temp)
            except OSError:
                pass


def atomic_write_pending_file(
    home: Path,
    subsystem: str,
    pending_id: str,
    text: str,
) -> None:
    """Atomically write one record through a private pending directory."""
    directory = _open_directory(
        home,
        subsystem,
        create=True,
        repair_mode=True,
    )
    if directory is None:
        raise FileNotFoundError("Pending directory was not created")
    try:
        if isinstance(directory, int):
            _write_posix(directory, pending_id, text)
        else:
            _write_portable(directory, pending_id, text)
    finally:
        _close_directory(directory)


def _quarantine_name(pending_id: str) -> str:
    return f".discard-{pending_id}-{secrets.token_hex(8)}.tmp"


def _restore_quarantined_record(
    directory: int | Path,
    target: str | Path,
    quarantine: str | Path,
    identity: tuple[int, int],
    *,
    stat_kwargs: dict,
    unlink_kwargs: dict,
) -> bool:
    """Restore a mismatching inode without overwriting a concurrent public ID."""
    link_kwargs = {"follow_symlinks": False}
    if isinstance(directory, int):
        link_kwargs.update(src_dir_fd=directory, dst_dir_fd=directory)
    try:
        os.link(quarantine, target, **link_kwargs)
    except FileExistsError:
        logger.error(
            "Pending deletion race: public ID occupied; recovery artifact "
            "retained as %s",
            quarantine,
        )
        return False
    except OSError as exc:
        logger.error(
            "Pending deletion race: recovery link failed for %s: %s",
            quarantine,
            exc,
        )
        return False

    try:
        os.unlink(quarantine, **unlink_kwargs)
        restored = os.stat(target, **stat_kwargs)
        _validate_record(restored, require_private_mode=True)
        if (restored.st_dev, restored.st_ino) != identity:
            raise OSError("restored public record identity changed")
        if isinstance(directory, int):
            os.fsync(directory)
    except OSError as exc:
        logger.error(
            "Pending deletion race: recovery links retained after cleanup "
            "failure for %s: %s",
            target,
            exc,
        )
        return False

    logger.error("Pending deletion race: recovery restored public ID %s", target)
    return True


def _delete_from_directory(
    directory: int | Path,
    pending_id: str,
    expected_identity: Optional[tuple[int, int]],
) -> bool:
    record_fd, opened = _open_record(directory, pending_id)
    identity = (opened.st_dev, opened.st_ino)
    name = _record_name(pending_id)
    if isinstance(directory, int):
        target: str | Path = name
        quarantine: str | Path = _quarantine_name(pending_id)
        rename_kwargs = {"src_dir_fd": directory, "dst_dir_fd": directory}
        stat_kwargs = {"dir_fd": directory, "follow_symlinks": False}
        unlink_kwargs = {"dir_fd": directory}
    else:
        target = directory / name
        quarantine = directory / _quarantine_name(pending_id)
        rename_kwargs = {}
        stat_kwargs = {"follow_symlinks": False}
        unlink_kwargs = {}
    try:
        if expected_identity is not None and identity != expected_identity:
            return False
        try:
            os.stat(quarantine, **stat_kwargs)
        except FileNotFoundError:
            pass
        else:
            return False
        os.rename(target, quarantine, **rename_kwargs)
        moved = os.stat(quarantine, **stat_kwargs)
        _validate_record(moved, require_private_mode=True)
        if (moved.st_dev, moved.st_ino) != identity:
            _restore_quarantined_record(
                directory,
                target,
                quarantine,
                (moved.st_dev, moved.st_ino),
                stat_kwargs=stat_kwargs,
                unlink_kwargs=unlink_kwargs,
            )
            return False
        os.unlink(quarantine, **unlink_kwargs)
        if isinstance(directory, int):
            os.fsync(directory)
        return True
    finally:
        os.close(record_fd)


def delete_pending_file(
    home: Path,
    subsystem: str,
    pending_id: str,
    *,
    expected_identity: Optional[tuple[int, int]] = None,
) -> bool:
    """Delete only the validated inode, never a replacement at its public name."""
    directory = _open_directory(home, subsystem)
    if directory is None:
        return False
    try:
        try:
            return _delete_from_directory(directory, pending_id, expected_identity)
        except FileNotFoundError:
            return False
    finally:
        _close_directory(directory)
