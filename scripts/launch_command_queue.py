from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commands-file", required=True)
    parser.add_argument("--max-parallel", type=int, default=8)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()

    commands = [
        line.strip()
        for line in Path(args.commands_file).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    pending = list(enumerate(commands, start=1))
    running: dict[int, tuple[str, subprocess.Popen[str]]] = {}

    while pending or running:
        while pending and len(running) < args.max_parallel:
            index, command = pending.pop(0)
            print(f"[start] {index}/{len(commands)} {command}", flush=True)
            running[index] = (
                command,
                subprocess.Popen(command, shell=True, text=True),
            )

        finished: list[tuple[int, str, int]] = []
        for index, (command, proc) in running.items():
            code = proc.poll()
            if code is not None:
                finished.append((index, command, code))

        for index, command, code in finished:
            del running[index]
            print(f"[done] {index}/{len(commands)} code={code}", flush=True)
            if code != 0:
                raise RuntimeError(f"command failed at index {index}: {command}")

        if pending or running:
            time.sleep(args.poll_seconds)

    print(f"completed={len(commands)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

