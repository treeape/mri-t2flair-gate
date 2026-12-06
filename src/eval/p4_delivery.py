"""Stage and verify the once-exported P4 prediction package."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import yaml

from src.data.dataset import split_cases
from src.eval.pilot import digest
from src.eval.validation import RUNS


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def frozen_settings(config, split):
    config_bytes = config.read_bytes().replace(b"\r\n", b"\n")
    cfg = yaml.safe_load(config_bytes)
    cases = split_cases(split, "test")
    ids_hash = sha256(",".join(sorted(cases)).encode())
    if (
        cfg["g3_status"] != "frozen"
        or not cfg["frozen_on"]
        or len(cases) != 73
        or cfg["split_sha256"] != digest(split)
        or cfg["test_ids_sha256"] != ids_hash
    ):
        raise ValueError(
            "P4 requires the frozen configuration and its fixed test split"
        )
    runs = {**RUNS, "DNI": cfg["fusion"]["DNI"]["run_id"]}
    return cfg, cases, runs, sha256(config_bytes)


def validate_manifest(manifest, cfg, cases, runs, config_hash):
    expected = {
        "split": "test",
        "cases": list(cases),
        "split_sha256": cfg["split_sha256"],
        "test_ids_sha256": cfg["test_ids_sha256"],
        "eval_config_sha256": config_hash,
        "prediction_count": len(cases) * len(runs),
        "array_count": len(cases) * (len(runs) + 2),
    }
    records = manifest["runs"]
    if (
        any(manifest.get(key) != value for key, value in expected.items())
        or set(records) != set(runs.values())
        or any(set(entries) != set(cases) for entries in records.values())
    ):
        raise ValueError("Package manifest does not match the frozen test inputs")


def staged_manifest(delivery, cfg, cases, runs, config_hash):
    raw = (delivery / "verification.json").read_bytes()
    manifest = json.loads(raw)
    validate_manifest(manifest, cfg, cases, runs, config_hash)
    evidence = json.loads((delivery / "intake.json").read_bytes())
    if (
        evidence["manifest_sha256"] != sha256(raw)
        or evidence["eval_config_sha256"] != config_hash
        or evidence["cases_verified_against_proc_v1"] != len(cases)
    ):
        raise ValueError("Stage and verify the P4 archive before evaluation")
    return manifest, evidence


def read_tag():
    git = ["git", "-c", f"safe.directory={Path.cwd().as_posix()}"]
    return {
        "g3_freeze_commit": subprocess.check_output(
            git + ["rev-parse", "g3-freeze^{commit}"], text=True
        ).strip(),
        "g3_freeze_tag_sha": subprocess.check_output(
            git + ["rev-parse", "g3-freeze"], text=True
        ).strip(),
        "g3_freeze_time": subprocess.check_output(
            git
            + [
                "for-each-ref",
                "--format=%(taggerdate:iso-strict)",
                "refs/tags/g3-freeze",
            ],
            text=True,
        ).strip(),
        "eval_config_sha256": sha256(
            subprocess.check_output(
                git + ["show", "g3-freeze:configs/eval_frozen.yaml"]
            )
        ),
    }


def check_proc(proc_tar, proc, cases, expected_hash):
    if digest(proc_tar) != expected_hash:
        raise ValueError("proc_v1 archive differs from the copy used for P4 export")
    members = {f"proc/{case}.npz": proc / f"{case}.npz" for case in cases}
    checked = set()
    with tarfile.open(proc_tar) as source:
        for member in source:
            path = members.get(member.name)
            if path is None:
                continue
            if not member.isfile() or member.name in checked:
                raise ValueError(f"Irregular proc_v1 entry: {member.name}")
            with source.extractfile(member) as stream:
                if sha256(stream.read()) != digest(path):
                    raise ValueError(f"Local test case {path} differs from proc_v1")
            checked.add(member.name)
    if checked != members.keys():
        raise ValueError("proc_v1 is missing test cases")


def stage(args):
    cfg, cases, runs, config_hash = frozen_settings(args.config, args.split)
    tag = read_tag()
    tag_time = datetime.fromisoformat(tag.pop("g3_freeze_time"))
    if config_hash != tag["eval_config_sha256"]:
        raise ValueError("Local evaluation config differs from g3-freeze")
    archive_hash = digest(args.archive)
    sidecar = args.checksum.read_text(encoding="utf-8").split()
    if len(sidecar) != 2 or (sidecar[0].lower(), sidecar[1].lstrip("*")) != (
        archive_hash,
        args.archive.name,
    ):
        raise ValueError("Test prediction ZIP does not match its SHA-256 sidecar")
    print(f"Verified ZIP SHA-256 {archive_hash}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as work, ZipFile(
        args.archive
    ) as source:
        manifest_bytes = source.read("verification.json")
        manifest = json.loads(manifest_bytes)
        validate_manifest(manifest, cfg, cases, runs, config_hash)
        if (
            any(manifest[key] != val for key, val in tag.items())
            or datetime.fromisoformat(manifest["g3_freeze_time"]) != tag_time
        ):
            raise ValueError(
                "Test prediction manifest differs from the fetched freeze tag"
            )
        metadata = {}
        expected = {"verification.json"}
        for run, records in manifest["runs"].items():
            expected.add(f"preds/{run}/run_meta.json")
            expected.update(f"preds/{run}/test/{case}.npz" for case in records)
        names = source.namelist()
        if set(names) != expected or len(names) != len(expected):
            raise ValueError(
                "Unexpected or duplicate member in the test prediction ZIP"
            )
        root = Path(work) / "delivery"
        root.mkdir()
        (root / "verification.json").write_bytes(manifest_bytes)
        for run, records in manifest["runs"].items():
            prefix = f"preds/{run}"
            target = root / prefix / "test"
            target.mkdir(parents=True)
            raw = source.read(f"{prefix}/run_meta.json")
            meta = json.loads(raw)
            expected_meta = {
                **tag,
                "run_id": run,
                "contract_version": cfg["contract_version"],
                "g3_freeze_time": manifest["g3_freeze_time"],
                "test_ids_sha256": cfg["test_ids_sha256"],
                "ckpt_sha256": cfg["checkpoint_sha256"][run],
                "splits_exported": ["test"],
            }
            if (
                any(meta.get(key) != val for key, val in expected_meta.items())
                or datetime.fromisoformat(meta["created_at"]) <= tag_time
            ):
                raise ValueError(f"{run}: export metadata conflicts with g3-freeze")
            (target.parent / "run_meta.json").write_bytes(raw)
            metadata[run] = {
                key: meta[key]
                for key in (
                    "ckpt_sha256",
                    "created_at",
                    "git_commit",
                    "precision",
                    "gpu",
                    "epoch",
                    "cu_used",
                )
            }
            for case, record in records.items():
                name = f"{case}.npz"
                data = source.read(f"{prefix}/test/{name}")
                if len(data) != record["bytes"] or sha256(data) != record["sha256"]:
                    raise ValueError(f"Invalid NPZ checksum or size: {run}/{name}")
                (target / name).write_bytes(data)
            print(f"{run}: {len(records)} prediction hashes checked", flush=True)
        proc_expected = next(
            line.split()[0]
            for line in Path("data/checksums.txt").read_text().splitlines()
            if line.split()[1:] == ["proc_v1.tar"]
        )
        if manifest["proc_v1_tar_sha256"] != proc_expected:
            raise ValueError(
                "Package was not exported from the registered proc_v1 archive"
            )
        check_proc(args.proc_tar, args.proc, cases, proc_expected)
        evidence = {
            **{k: v for k, v in manifest.items() if k not in {"runs", "cases"}},
            "cases_verified_against_proc_v1": len(cases),
            "archive": args.archive.name,
            "archive_bytes": args.archive.stat().st_size,
            "archive_sha256": archive_hash,
            "manifest_sha256": sha256(manifest_bytes),
            "exports": metadata,
        }
        (root / "intake.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )
        root.rename(args.output)
    print(
        f"{len(cases)} test subjects match proc_v1; verified delivery in {args.output}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checksum", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--proc", type=Path, default=Path("proc"))
    parser.add_argument("--proc-tar", type=Path, default=Path("proc_v1.tar"))
    stage(parser.parse_args())


if __name__ == "__main__":
    main()
