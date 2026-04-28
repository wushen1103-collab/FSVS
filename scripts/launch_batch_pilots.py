from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python-bin", required=True)
    parser.add_argument("--pilot-script", required=True)
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--gpu-indices", nargs="+", type=int, required=True)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()

    configs = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    pending = list(configs)
    running: dict[int, tuple[dict[str, object], subprocess.Popen[str]]] = {}

    while pending or running:
        free_gpus = [gpu for gpu in args.gpu_indices if gpu not in running]
        while pending and free_gpus:
            cfg = pending.pop(0)
            gpu = free_gpus.pop(0)
            cmd = [args.python_bin, args.pilot_script]
            for key, value in cfg.items():
                if key == "log_path":
                    continue
                key = "--" + key.replace("_", "-")
                cmd.extend([key, str(value)])
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            if "PYTHONPATH" not in env:
                env["PYTHONPATH"] = str(Path(args.pilot_script).resolve().parents[1] / "src")
            else:
                env["PYTHONPATH"] = str(Path(args.pilot_script).resolve().parents[1] / "src") + os.pathsep + env["PYTHONPATH"]
            log_path = Path(cfg["log_path"])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env, text=True)
            running[gpu] = (cfg, proc)

        finished = []
        for gpu, (cfg, proc) in running.items():
            code = proc.poll()
            if code is not None:
                finished.append((gpu, cfg, code))
        for gpu, cfg, code in finished:
            del running[gpu]
            if code != 0:
                raise RuntimeError(f"batch pilot failed on GPU {gpu}: {cfg['holdout_target']} seed={cfg['seed']} code={code}")
        if pending or running:
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    sys.exit(main())
