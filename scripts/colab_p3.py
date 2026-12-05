"""Run one P3 step inside Colab and account for its runtime."""

from datetime import datetime, timezone
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
from threading import Timer
from time import monotonic


STEP_HOURS = {"C": 6, "S_w1": 4, "SEG": 7, "S_w3": 4, "S_w0.3": 4, "export": 2}


def unpack_verified(source: Path, target: Path, digest: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    local = target / source.name
    shutil.copyfile(source, local)
    with local.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 differs for {source.name}")
    with tarfile.open(local) as archive:
        archive.extractall(target, filter="data")


def write_record(path: Path, record: dict) -> None:
    pending = path.with_suffix(".json.part")
    pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def stream_training(command: list[str], repo: Path, logfile: Path, timeout: float) -> None:
    with logfile.open("a", encoding="utf-8") as log, subprocess.Popen(
        command, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, start_new_session=True,
    ) as proc:
        def stop() -> None:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        timer = Timer(timeout, stop)
        timer.daemon = True
        timer.start()
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = proc.wait()
        except BaseException:
            stop()
            raise
        finally:
            timer.cancel()
        if returncode != 0:
            raise RuntimeError(f"Training step stopped with exit code {returncode}. See {logfile.name}.")


def launch(
    *,
    step: str,
    gpu: str,
    project: Path,
    repo: Path,
    work: Path,
    data_name: str,
    data_sha256: str,
    source_commit: str,
    cap: float,
    cu_rate: float,
    extra_cu: float,
    with_w03: bool,
    started: float,
    disconnect,
    training_commit: str | None = None,
) -> None:
    if gpu not in {"Tesla T4", "NVIDIA T4", "NVIDIA L4"}:
        raise ValueError("Select a T4 or L4 runtime before starting P3")
    if (
        not all(map(math.isfinite, (cap, cu_rate, extra_cu)))
        or not 0 < cap <= 70 or cu_rate < 0 or extra_cu < 0
    ):
        raise ValueError("P3 needs an approved cap up to 70 CU and nonnegative usage values")
    rate = cu_rate or (4.8 if gpu == "NVIDIA L4" else 2.0)
    safety_rate = max(rate, 6.0 if gpu == "NVIDIA L4" else 2.5)
    ledger = work / "sessions"
    ledger.mkdir(parents=True, exist_ok=True)
    used_bound = extra_cu + sum(
        json.loads(path.read_text())["cu_bound"] for path in ledger.glob("*.json")
    )
    guarded_seconds = min(STEP_HOURS[step] * 3600, (cap - used_bound) * 3600 / safety_rate)
    available = guarded_seconds - (monotonic() - started)
    if available < 180:
        raise RuntimeError("Remaining P3 budget is too small for a training session")
    started_at = datetime.now(timezone.utc)
    record_path = ledger / f"{started_at:%Y%m%dT%H%M%S%fZ}_{step}.json"
    record = {
        "step": step, "gpu": gpu, "status": "running", "git_commit": source_commit,
        "utc_started": started_at.isoformat(), "cu_per_hour_estimate": rate,
        "cu_per_hour_upper_bound": safety_rate, "p3_cap": cap,
        "cu_bound": guarded_seconds * safety_rate / 3600,
    }
    if training_commit is not None:
        record["training_git_commit"] = training_commit
    write_record(record_path, record)
    watchdog = Timer(available, disconnect)
    watchdog.daemon = True
    watchdog.start()
    status = "interrupted"
    try:
        data = repo / "inputs"
        unpack_verified(project / data_name, data, data_sha256)
        command = [
            sys.executable, "-u", "-m", "src.train.p3_production", step,
            "--proc_root", str(data / "proc"), "--input_manifest", str(data / "p3_inputs.json"),
            "--input_sha256", data_sha256, "--source_commit", source_commit,
            "--work_root", str(work), "--cache_root", str(repo / "slice_cache"),
            "--cu_per_hour", str(rate),
        ]
        if step == "export" and with_w03:
            command.append("--with_w03")
        if training_commit is not None:
            command.extend(("--training_commit", training_commit))
        timeout = guarded_seconds - (monotonic() - started) - 120
        if timeout < 60:
            raise RuntimeError("The session guard expired while verifying the P3 archive")
        print(f"P3 {step} · {gpu} · {guarded_seconds / 3600:.2f} h 超时上限", flush=True)
        stream_training(command, repo, record_path.with_suffix(".log"), timeout)
        status = "complete"
        print(f"P3 {step} complete. Progress is saved in {work.name}.", flush=True)
    finally:
        elapsed = monotonic() - started
        record.update({
            "status": status,
            "seconds_before_sync": elapsed,
            "cu_estimate_before_sync": elapsed * rate / 3600,
            "cu_bound": min(guarded_seconds, elapsed + 120) * safety_rate / 3600,
            "utc_finished": datetime.now(timezone.utc).isoformat(),
        })
        write_record(record_path, record)
