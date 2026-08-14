from __future__ import annotations

import ctypes
import errno
import os
import platform
from pathlib import Path


LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1

ACCESS_FS_EXECUTE = 1 << 0
ACCESS_FS_WRITE_FILE = 1 << 1
ACCESS_FS_READ_FILE = 1 << 2
ACCESS_FS_READ_DIR = 1 << 3
ACCESS_FS_REMOVE_DIR = 1 << 4
ACCESS_FS_REMOVE_FILE = 1 << 5
ACCESS_FS_MAKE_CHAR = 1 << 6
ACCESS_FS_MAKE_DIR = 1 << 7
ACCESS_FS_MAKE_REG = 1 << 8
ACCESS_FS_MAKE_SOCK = 1 << 9
ACCESS_FS_MAKE_FIFO = 1 << 10
ACCESS_FS_MAKE_BLOCK = 1 << 11
ACCESS_FS_MAKE_SYM = 1 << 12
ACCESS_FS_REFER = 1 << 13
ACCESS_FS_TRUNCATE = 1 << 14
ACCESS_FS_IOCTL_DEV = 1 << 15

READ_ACCESS = ACCESS_FS_EXECUTE | ACCESS_FS_READ_FILE | ACCESS_FS_READ_DIR
WRITE_ACCESS_V1 = (
    ACCESS_FS_WRITE_FILE
    | ACCESS_FS_REMOVE_DIR
    | ACCESS_FS_REMOVE_FILE
    | ACCESS_FS_MAKE_CHAR
    | ACCESS_FS_MAKE_DIR
    | ACCESS_FS_MAKE_REG
    | ACCESS_FS_MAKE_SOCK
    | ACCESS_FS_MAKE_FIFO
    | ACCESS_FS_MAKE_BLOCK
    | ACCESS_FS_MAKE_SYM
)

PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
PR_SET_DUMPABLE = 4
SECCOMP_MODE_FILTER = 2
SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000

BPF_LD_W_ABS = 0x20
BPF_JMP_JEQ_K = 0x15
BPF_JMP_JGE_K = 0x35
BPF_RET_K = 0x06

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7
X32_SYSCALL_BIT = 0x40000000


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class _SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_ushort),
        ("jt", ctypes.c_ubyte),
        ("jf", ctypes.c_ubyte),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


def _syscall_numbers() -> tuple[int, int, int]:
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64", "aarch64", "arm64", "riscv64"}:
        return 444, 445, 446
    raise OSError(errno.ENOSYS, f"Landlock unsupported architecture: {machine}")


def landlock_abi() -> int:
    try:
        create_ruleset, _, _ = _syscall_numbers()
    except OSError:
        return 0
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(create_ruleset, 0, 0, LANDLOCK_CREATE_RULESET_VERSION)
    return int(result) if result >= 0 else 0


def _handled_access(abi: int) -> int:
    access = READ_ACCESS | WRITE_ACCESS_V1
    if abi >= 2:
        access |= ACCESS_FS_REFER
    if abi >= 3:
        access |= ACCESS_FS_TRUNCATE
    if abi >= 5:
        access |= ACCESS_FS_IOCTL_DEV
    return access


def landlock_full_access(abi: int | None = None) -> int:
    return _handled_access(abi if abi is not None else max(landlock_abi(), 1))


def apply_landlock_rules(rules: list[tuple[Path, int]]) -> int:
    abi = landlock_abi()
    if abi <= 0:
        raise OSError(errno.ENOSYS, "Landlock is unavailable")

    create_ruleset, add_rule, restrict_self = _syscall_numbers()
    libc = ctypes.CDLL(None, use_errno=True)
    handled = _handled_access(abi)
    ruleset_attr = _RulesetAttr(handled_access_fs=handled)
    ruleset_fd = libc.syscall(
        create_ruleset,
        ctypes.byref(ruleset_attr),
        ctypes.sizeof(ruleset_attr),
        0,
    )
    if ruleset_fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))

    def add_path(path: Path, allowed: int) -> None:
        if not path.exists():
            return
        if path.is_file():
            allowed &= ~ACCESS_FS_READ_DIR
        path_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            attr = _PathBeneathAttr(
                allowed_access=allowed & handled,
                parent_fd=path_fd,
                reserved=0,
            )
            result = libc.syscall(
                add_rule,
                ruleset_fd,
                LANDLOCK_RULE_PATH_BENEATH,
                ctypes.byref(attr),
                0,
            )
            if result < 0:
                error = ctypes.get_errno()
                raise OSError(error, f"Landlock rule failed for {path}: {os.strerror(error)}")
        finally:
            os.close(path_fd)

    try:
        unique_rules: dict[Path, int] = {}
        for path, allowed in rules:
            resolved = path.resolve()
            unique_rules[resolved] = unique_rules.get(resolved, 0) | allowed
        for path, allowed in unique_rules.items():
            add_path(path, allowed)

        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        if libc.syscall(restrict_self, ruleset_fd, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    finally:
        os.close(ruleset_fd)
    return abi


def apply_landlock(read_paths: list[Path], write_paths: list[Path]) -> int:
    full_access = landlock_full_access()
    rules = [(path, READ_ACCESS) for path in read_paths]
    rules.extend((path, full_access) for path in write_paths)
    return apply_landlock_rules(rules)


def _blocked_socket_syscalls() -> list[int]:
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        return [41, 42, 43, 44, 46, 49, 50, 53, 288, 299, 307, 425, 426, 427]
    if machine in {"aarch64", "arm64"}:
        return [198, 199, 200, 201, 202, 203, 206, 211, 242, 243, 269, 425, 426, 427]
    raise OSError(errno.ENOSYS, f"seccomp network filter unsupported architecture: {machine}")


def _audit_architecture() -> tuple[int, bool]:
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        return AUDIT_ARCH_X86_64, True
    if machine in {"aarch64", "arm64"}:
        return AUDIT_ARCH_AARCH64, False
    raise OSError(errno.ENOSYS, f"seccomp unsupported architecture: {machine}")


def make_non_dumpable() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def apply_network_seccomp() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    audit_arch, block_x32 = _audit_architecture()
    instructions = [
        _SockFilter(BPF_LD_W_ABS, 0, 0, 4),
        _SockFilter(BPF_JMP_JEQ_K, 1, 0, audit_arch),
        _SockFilter(BPF_RET_K, 0, 0, SECCOMP_RET_KILL_PROCESS),
        _SockFilter(BPF_LD_W_ABS, 0, 0, 0),
    ]
    if block_x32:
        instructions.extend(
            [
                _SockFilter(BPF_JMP_JGE_K, 0, 1, X32_SYSCALL_BIT),
                _SockFilter(BPF_RET_K, 0, 0, SECCOMP_RET_ERRNO | errno.EPERM),
            ]
        )
    for syscall_number in _blocked_socket_syscalls():
        instructions.append(_SockFilter(BPF_JMP_JEQ_K, 0, 1, syscall_number))
        instructions.append(_SockFilter(BPF_RET_K, 0, 0, SECCOMP_RET_ERRNO | errno.EPERM))
    instructions.append(_SockFilter(BPF_RET_K, 0, 0, SECCOMP_RET_ALLOW))
    array_type = _SockFilter * len(instructions)
    filters = array_type(*instructions)
    program = _SockFprog(len=len(instructions), filter=filters)

    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(program)) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
