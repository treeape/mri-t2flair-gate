"""Create a Colab notebook to recover the P3 delivery from saved predictions."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from textwrap import dedent


def resolve_commit(ref: str) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], text=True,
    ).strip()


def make_notebook(data: Path, training_ref: str, export_ref: str, repair_missing: bool = False) -> Path:
    packaging = resolve_commit("HEAD")
    paths = (
        "data/split.json", "configs/p3_production.json", "src/data/dataset.py", "src/models",
        "src/infer", "src/train/p2_pilot.py", "src/train/p3_production.py", "src/train/segmentation.py",
        "scripts/colab_p3.py", "scripts/package_p2.py", "scripts/repack_p3_delivery.py",
    )
    source = subprocess.check_output(["git", "archive", "--format=tar.gz", packaging, *paths])
    input_hash, filename = data.with_suffix(".tar.sha256").read_text().split()
    if filename != data.name or len(input_hash) != 64:
        raise ValueError("Expected the checksum file for the staged P3 input")
    setup = dedent("""
        from base64 import b64decode
        from datetime import datetime, timezone
        import hashlib
        from io import BytesIO
        import json
        from pathlib import Path
        import runpy
        import shutil
        import subprocess
        import sys
        import tarfile
        from threading import Timer
        from time import monotonic
        from google.colab import drive, runtime

        started = monotonic()
        budget = 70.0
        repair_missing = __REPAIR__
        local = Path("/content/p3_recovered_delivery")
        repo = Path("/content/p3_repack_source")
        mounted = False
        keep_for_download = False
        try:
            nvidia_smi = shutil.which("nvidia-smi")
            gpu = "CPU"
            if nvidia_smi:
                probe = subprocess.run(
                    [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=10,
                )
                if probe.returncode == 0 and probe.stdout.strip():
                    gpu = probe.stdout.strip()
            if repair_missing and gpu not in {"Tesla T4", "NVIDIA T4", "NVIDIA L4"}:
                raise RuntimeError("缺件补跑需要 T4 或 L4 GPU。")
            if not repair_missing and gpu != "CPU":
                raise RuntimeError("请把硬件加速器设为「无」，在 CPU 运行时重新打开本笔记本。")
            if gpu == "CPU":
                rate, bound_rate = 0.08, 0.25
            elif gpu == "NVIDIA L4":
                rate, bound_rate = 4.8, 6.0
            else:
                rate, bound_rate = 2.0, 2.5
            step = "repair" if repair_missing else "repack"
            drive.mount("/content/drive", timeout_ms=120000)
            mounted = True
            project = Path("/content/drive/MyDrive/MRI_T2FLAIR_shared")
            work = project / "A_p3_production_20261204"
            sessions = work / "sessions"
            p3_used_bound = sum(json.loads(path.read_text())["cu_bound"] for path in sessions.glob("*.json"))
            session_limit = (105 if repair_missing else 45) * 60
            guard_seconds = min(session_limit, (budget - p3_used_bound) * 3600 / bound_rate)
            remaining = lambda: guard_seconds - (monotonic() - started)
            if remaining() < 120:
                raise RuntimeError("P3 剩余预算不足以启动恢复会话。")
            watchdog = Timer(remaining(), runtime.unassign)
            watchdog.daemon = True
            watchdog.start()
            source = b64decode(__SOURCE__)
            if hashlib.sha256(source).hexdigest() != __SOURCE_SHA__:
                raise RuntimeError("恢复脚本 SHA-256 校验失败。")
            repo.mkdir(exist_ok=True)
            with tarfile.open(fileobj=BytesIO(source), mode="r:gz") as archive:
                archive.extractall(repo, filter="data")
            helpers = runpy.run_path(str(repo / "scripts/colab_p3.py"))
            session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            record = sessions / f"{session_id}_{step}.json"
            details = {
                "step": step, "gpu": gpu, "status": "running",
                "git_commit": __PACKAGING__, "training_git_commit": __TRAINING__,
                "source_export_git_commit": __EXPORT__,
                "cu_per_hour_estimate": rate, "cu_per_hour_upper_bound": bound_rate,
                "p3_cap": budget, "cu_bound": guard_seconds * bound_rate / 3600,
            }
            helpers["write_record"](record, details)
            command = [
                sys.executable, "-u", "-m", "scripts.repack_p3_delivery",
                "--data", str(project / __DATA__), "--data-sha256", __DATA_SHA__,
                "--work", str(work), "--output", str(local), "--training-commit", __TRAINING__,
                "--export-commit", __EXPORT__, "--packaging-commit", __PACKAGING__,
            ]
            if repair_missing:
                command.extend(("--repair-missing", "--cu-per-hour", str(rate)))
            sync_allowance = 900 if repair_missing else 600
            try:
                helpers["stream_training"](
                    command, repo, Path(f"/content/p3_{step}.log"),
                    max(30, remaining() - min(sync_allowance, remaining() / 3)),
                )
            except Exception:
                details["status"] = "interrupted"
                elapsed = monotonic() - started
                details["cu_estimate_before_sync"] = elapsed * rate / 3600
                details["cu_bound"] = min(guard_seconds, elapsed + 120) * bound_rate / 3600
                helpers["write_record"](record, details)
                raise
            keep_for_download = True
            delivery = work / "delivery_recovered" / session_id
            delivery.mkdir(parents=True)
            for name in ("A_to_B_P3_val_predictions.zip", "A_to_B_P3_val_predictions.zip.sha256"):
                partial = delivery / (name + ".part")
                shutil.copyfile(local / name, partial)
                partial.rename(delivery / name)
            details["status"] = "packaged_for_sync"
            details["seconds_before_sync"] = monotonic() - started
            details["cu_estimate_before_sync"] = details["seconds_before_sync"] * rate / 3600
            helpers["write_record"](record, details)
            sync_seconds = int(min(sync_allowance, remaining() - 10))
            if sync_seconds < 1:
                raise RuntimeError("当前会话已接近算力上限。")
            drive.flush_and_unmount(timeout_ms=sync_seconds * 1000)
            mounted = False
            keep_for_download = False
            print(f"P3 {step} synced. Drive path: {delivery.relative_to(work)}", flush=True)
        finally:
            if keep_for_download:
                print(f"ZIP 和 SHA-256 已在 {local}。可从 Colab 左侧文件面板下载。", flush=True)
            else:
                try:
                    if mounted:
                        drive.flush_and_unmount(timeout_ms=90000)
                finally:
                    runtime.unassign()
    """).lstrip()
    for token, value in {
        "__SOURCE__": b64encode(source).decode("ascii"), "__SOURCE_SHA__": sha256(source).hexdigest(),
        "__DATA__": data.name, "__DATA_SHA__": input_hash, "__PACKAGING__": packaging,
        "__TRAINING__": resolve_commit(training_ref), "__EXPORT__": resolve_commit(export_ref),
        "__REPAIR__": repair_missing,
    }.items():
        setup = setup.replace(token, repr(value))
    compile(setup, "P3_recovery", "exec")
    notebook = {
        "cells": [{
            "cell_type": "code", "execution_count": None,
            "metadata": {"id": "p3_recovery"}, "outputs": [],
            "source": setup.splitlines(keepends=True),
        }],
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    if repair_missing:
        notebook["metadata"]["accelerator"] = "GPU"
    output = data.with_name(
        "20261205_P3_repair_missing.ipynb" if repair_missing else "20261205_P3_CPU_repack_fix.ipynb"
    )
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--training-commit", required=True)
    parser.add_argument("--export-commit", required=True)
    parser.add_argument("--repair-missing", action="store_true")
    options = parser.parse_args()
    print(make_notebook(options.data, options.training_commit, options.export_commit, options.repair_missing))


if __name__ == "__main__":
    main()
