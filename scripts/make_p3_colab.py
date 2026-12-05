"""Generate the pinned P3 Colab launcher and source archive."""

import argparse
from base64 import b64encode
from hashlib import file_digest, sha256 as hash_bytes
import json
from pathlib import Path
import subprocess
from textwrap import dedent


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def make_notebook(data: Path, output: Path, cap: float, training_commit: str | None = None) -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    digest = sha256(data)
    if data.with_suffix(".tar.sha256").read_text().split() != [digest, data.name]:
        raise ValueError("The P3 input archive does not match its staged SHA-256")
    paths = [
        "data/split.json", "configs/p3_production.json", "src/data/dataset.py", "src/models",
        "src/infer", "src/train/p2_pilot.py", "src/train/p3_production.py",
        "src/train/segmentation.py", "scripts/package_p2.py", "scripts/colab_p3.py",
    ]
    if training_commit is None:
        source = output / "20261204_P3_source.tar"
        subprocess.run([
            "git", "archive", "--format=tar", f"--output={source}", commit, *paths,
        ], check=True)
        source_sha = sha256(source)
        embedded_source = None
        notebook_name = "20261204_P3_formal.ipynb"
    else:
        training_commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{training_commit}^{{commit}}"], text=True,
        ).strip()
        source = output / "20261205_P3_export_source.tar.gz"
        payload = subprocess.check_output(["git", "archive", "--format=tar.gz", commit, *paths])
        source_sha = hash_bytes(payload).hexdigest()
        embedded_source = b64encode(payload).decode("ascii")
        notebook_name = "20261205_P3_export_fix.ipynb"
    setup = dedent("""
        from base64 import b64decode
        import hashlib
        from pathlib import Path
        import runpy
        import shutil
        import subprocess
        import tarfile
        from time import monotonic
        from google.colab import drive, runtime

        STEP = __STEP__
        P3_CU_LIMIT = __CAP__
        CU_PER_HOUR = 0.0  # Set to the resource panel rate if available.
        EXTRA_P3_CU = 0.0  # Earlier P3 usage absent from the Drive session ledger.
        EXPORT_W03 = True

        started = monotonic()
        mounted = False
        try:
            if not shutil.which("nvidia-smi"):
                raise RuntimeError("请先选择 T4 GPU 并连接。")
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=10
            ).strip()
            if gpu not in {"Tesla T4", "NVIDIA T4", "NVIDIA L4"}:
                raise RuntimeError(f"请使用 T4 或 L4，当前为 {gpu}。")
            drive.mount("/content/drive", timeout_ms=120000)
            mounted = True
            project = Path("/content/drive/MyDrive/MRI_T2FLAIR_shared")
            repo = Path("/content/p3_production")
            repo.mkdir(exist_ok=True)
            source = repo / __SOURCE__
            embedded_source = __EMBEDDED_SOURCE__
            if embedded_source is None:
                shutil.copyfile(project / source.name, source)
            else:
                source.write_bytes(b64decode(embedded_source))
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != __SOURCE_SHA__:
                    raise RuntimeError("训练代码包的 SHA-256 校验失败。")
            with tarfile.open(source) as archive:
                archive.extractall(repo, filter="data")
            launch = runpy.run_path(str(repo / "scripts" / "colab_p3.py"))["launch"]
            launch(
                step=STEP, gpu=gpu, project=project, repo=repo,
                work=project / "A_p3_production_20261204",
                data_name=__DATA__, data_sha256=__DATA_SHA__, source_commit=__COMMIT__,
                cap=P3_CU_LIMIT, cu_rate=CU_PER_HOUR, extra_cu=EXTRA_P3_CU,
                with_w03=EXPORT_W03, started=started, disconnect=runtime.unassign,
                training_commit=__TRAINING_COMMIT__,
            )
        finally:
            try:
                if mounted:
                    drive.flush_and_unmount(timeout_ms=90000)
            finally:
                runtime.unassign()
    """).lstrip()
    for token, value in {
        "__CAP__": cap, "__STEP__": "export" if training_commit else "C",
        "__SOURCE__": source.name, "__SOURCE_SHA__": source_sha,
        "__EMBEDDED_SOURCE__": embedded_source, "__TRAINING_COMMIT__": training_commit,
        "__DATA__": data.name, "__DATA_SHA__": digest, "__COMMIT__": commit,
    }.items():
        setup = setup.replace(token, repr(value))
    compile(setup, "colab_P3", "exec")
    notebook = {
        "cells": [{
            "cell_type": "code", "execution_count": None,
            "metadata": {"id": "p3_formal"}, "outputs": [],
            "source": setup.splitlines(keepends=True),
        }],
        "metadata": {
            "colab": {"provenance": []}, "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    path = output / notebook_name
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Source {commit}: {source.name if embedded_source is None else 'embedded in notebook'}")
    print(f"Colab notebook: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cu-limit", type=float, required=True)
    parser.add_argument("--training-commit", help="Build an export recovery notebook for this training commit")
    args = parser.parse_args()
    if not 0 < args.cu_limit <= 70:
        parser.error("Use the approved P3 limit, up to 70 CU")
    make_notebook(args.data, args.data.parent, args.cu_limit, args.training_commit)


if __name__ == "__main__":
    main()
