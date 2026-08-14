from __future__ import annotations

import argparse
import base64
import json
import os
import resource
import shutil
import signal
import sys
import tempfile
from pathlib import Path

from pip_code.sandbox.landlock import (
    apply_landlock,
    apply_landlock_rules,
    apply_network_seccomp,
    landlock_abi,
    landlock_full_access,
    make_non_dumpable,
)


def encode_policy(policy: dict) -> str:
    raw = json.dumps(policy, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_policy(value: str) -> dict:
    return json.loads(base64.urlsafe_b64decode(value.encode("ascii")))


def _set_limits(limits: dict) -> None:
    process_budget = limits.get("max_processes")
    if process_budget is not None:
        current_processes = 0
        proc_root = Path("/proc")
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if entry.stat().st_uid == os.getuid():
                    current_processes += 1
            except OSError:
                continue
    values = {
        resource.RLIMIT_CPU: limits.get("cpu_seconds"),
        resource.RLIMIT_AS: limits.get("memory_bytes"),
        resource.RLIMIT_NPROC: (
            current_processes + int(process_budget)
            if process_budget is not None
            else None
        ),
        resource.RLIMIT_NOFILE: limits.get("max_open_files"),
        resource.RLIMIT_FSIZE: limits.get("max_file_size_bytes"),
    }
    for kind, value in values.items():
        if value is not None:
            resource.setrlimit(kind, (int(value), int(value)))


def _run_sandboxed(policy: dict, command: list[str]) -> int:
    temp_root = Path(tempfile.mkdtemp(prefix="pip-code-landlock-"))
    if "rules" in policy:
        rules = [(Path(path), int(access)) for path, access in policy["rules"]]
        rules.append((temp_root, landlock_full_access()))
        apply_landlock_rules(rules)
    else:
        read_paths = [Path(path) for path in policy.get("read_paths", [])]
        write_paths = [Path(path) for path in policy.get("write_paths", [])]
        write_paths.append(temp_root)
        apply_landlock(read_paths, write_paths)
    make_non_dumpable()
    child_pid = os.fork()
    if child_pid == 0:
        try:
            os.environ["HOME"] = str(temp_root)
            os.environ["TMPDIR"] = str(temp_root)
            os.environ["TMP"] = str(temp_root)
            os.environ["TEMP"] = str(temp_root)
            _set_limits(policy.get("limits", {}))
            if not policy.get("network_access", False):
                apply_network_seccomp()
            os.execvpe(command[0], command, os.environ)
        except Exception as exc:
            print(f"pip-code landlock exec failed: {exc}", file=sys.stderr)
            os._exit(126)

    def forward_signal(signum, _frame):
        try:
            os.kill(child_pid, signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, forward_signal)
    signal.signal(signal.SIGINT, forward_signal)
    try:
        _, status = os.waitpid(child_pid, 0)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    return 126


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--policy")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.probe:
        abi = landlock_abi()
        print(abi)
        raise SystemExit(0 if abi > 0 else 1)
    if not args.policy or not args.command:
        print("landlock_exec requires --policy and a command", file=sys.stderr)
        raise SystemExit(2)
    command = args.command[1:] if args.command[0] == "--" else args.command
    try:
        raise SystemExit(_run_sandboxed(decode_policy(args.policy), command))
    except Exception as exc:
        print(f"pip-code landlock setup failed: {exc}", file=sys.stderr)
        raise SystemExit(126)


if __name__ == "__main__":
    main()
