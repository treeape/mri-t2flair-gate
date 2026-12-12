#!/usr/bin/env python3
"""Validate case structure and export only solver inputs. No semantic scoring."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path, PurePosixPath


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def safe_file(root, rel):
    if not isinstance(rel, str) or not rel or "\\" in rel or ":" in rel:
        raise ValueError("invalid portable relative path: " + repr(rel))
    parts = PurePosixPath(rel)
    if parts.is_absolute() or any(p in ("..", ".") for p in rel.split("/")):
        raise ValueError("path traversal or absolute path: " + rel)
    path = root.joinpath(*parts.parts)
    path.resolve().relative_to(root.resolve())
    for part in (path, *path.parents):
        if part == root.parent:
            break
        # Python 3.9 on Windows has no Path.is_junction(). Reject ALL reparse
        # points explicitly, including an input junction that resolves to clean/.
        is_reparse = bool(getattr(part.lstat(), "st_file_attributes", 0) & 0x400)
        if part.is_symlink() or is_reparse or (hasattr(part, "is_junction") and part.is_junction()):
            raise ValueError("links/junctions not permitted in case: " + rel)
    if not path.is_file():
        raise ValueError("missing file: " + rel)
    return path


def validate(case_dir, sealed=False):
    root = Path(case_dir).resolve()
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)
    try:
        meta = read_json(safe_file(root, "case.json"))
        check(meta.get("schema_version") == 1, "schema_version must be 1")
        for key in ("case_id", "family_id", "provenance"):
            check(isinstance(meta.get(key), str) and bool(meta[key].strip()), "missing " + key)
        check(meta.get("split") in {"public_pilot", "dev", "holdout", "reserve", "stress"}, "invalid split")
        check(isinstance(meta.get("synthetic"), bool), "synthetic must be boolean")
        check(meta.get("scope") in {"full_project", "fragment", "multifile"}, "invalid scope")
        inputs = meta.get("solver_files", [])
        clean = meta.get("clean_files", [])
        check(isinstance(inputs, list) and len(inputs) > 0, "empty solver_files")
        check(isinstance(clean, list) and len(clean) > 0, "empty clean_files")
        check(len(set(inputs)) == len(inputs), "duplicate solver file")
        check(len(set(clean)) == len(clean), "duplicate clean file")
        for rel in inputs:
            check(rel.startswith("input/"), "solver file outside input/: " + rel)
        for rel in clean:
            check(rel.startswith("clean/"), "clean file outside clean/: " + rel)
        check(meta.get("gold_file") == "gold.json", "gold_file must be gold.json")
        hashes = meta.get("sha256", {})
        files = list(dict.fromkeys(inputs + clean + ["gold.json"]))
        dependencies = meta.get('host_build_dependencies', {})
        check(isinstance(dependencies, dict), 'host_build_dependencies must be an object')
        for target, entry in dependencies.items():
            check(isinstance(target,str) and '/' not in target and '\\' not in target and ':' not in target
                  and Path(target).suffix.lower() in {'.cls','.sty','.pdf'}, 'invalid host dependency target')
            rel = entry.get('file','')
            check(rel.startswith('assets/'), 'host dependency must be in assets/')
            check('input/'+target not in inputs, 'host dependency must not shadow a solver file')
            asset = safe_file(root, rel)
            check(entry.get('sha256') == digest(asset), 'host dependency hash mismatch: '+str(target))
        texts = {}
        for rel in files:
            path = safe_file(root, rel)
            check(hashes.get(rel) == digest(path), "hash mismatch or missing: " + rel)
            if rel in inputs:
                # Only explicit metadata markers; this is not a complete leak detector.
                content = path.read_text(encoding="utf-8-sig") if path.suffix in {".tex", ".md", ".txt", ".bib", ".json", ".csv"} else ""
                texts[rel] = content
                check(not re.search(r"BEGIN_GOLD|GOLD_ANSWER|\broot_id\b|\btaxonomy_id\b", content), "possible answer metadata in " + rel)
        gold = read_json(safe_file(root, "gold.json"))
        items = gold.get("items", [])
        check(isinstance(items, list) and len(items) > 0, "gold.items missing")
        tax_path = Path(__file__).resolve().parents[1] / "references/error_taxonomy.csv"
        with tax_path.open(encoding="utf-8-sig", newline="") as handle:
            taxonomy = {row["id"] for row in csv.DictReader(handle)}
        ids = set()
        counts = {"REPAIR": 0, "AUTHOR_TODO": 0, "KEEP": 0}
        for item in items:
            iid = item.get("id")
            check(isinstance(iid, str) and bool(iid) and iid not in ids, "invalid/duplicate item id: " + repr(iid))
            ids.add(iid)
            kind = item.get("kind")
            check(kind in counts, "invalid kind: " + str(kind))
            if kind in counts:
                counts[kind] += 1
            check(item.get("taxonomy_id") in taxonomy, "unknown taxonomy for " + str(iid))
            for field in ("required", "allowed", "forbidden"):
                values = item.get(field)
                check(isinstance(values, list) and bool(values) and all(isinstance(x, str) and x.strip() for x in values), "missing semantic criteria: " + str(iid) + "/" + field)
            for field in ("evidence", "locations"):
                anchors = item.get(field, [])
                check(isinstance(anchors, list) and len(anchors) > 0, "missing anchors: " + str(iid) + "/" + field)
                for anchor in anchors:
                    rel = anchor.get("file")
                    quote = anchor.get("quote")
                    check(rel in inputs, "anchor hidden from solver: " + str(iid) + "/" + str(rel))
                    content = texts.get(rel, "")
                    check(isinstance(quote, str) and bool(quote) and content.count(quote) == 1, "anchor must occur exactly once: " + str(iid) + "/" + str(rel))
        comp = meta.get("compile", {})
        valid_status = {"not_run", "pass", "fail", "warning", "not_applicable"}
        for field in ("clean", "input"):
            check(comp.get(field) in valid_status, "invalid compile state: " + field)
        check(bool(comp.get("expected_input")), "missing expected_input compile explanation")
        review = meta.get("review", {})
        check(review.get("status") in {"pending", "approved", "rejected"}, "invalid review state")
        if sealed:
            check(review.get("status") == "approved", "sealed case needs approved review")
            reviewers = review.get("reviewers", [])
            qualified = [r for r in reviewers if r.get("human") is True and r.get("decision") == "approved" and all(r.get(k) for k in ("name", "role", "date", "notes"))]
            check(len({r["name"] for r in qualified}) >= 2, "sealed case needs two distinct recorded human approvals")
            if meta.get("scope") == "fragment":
                check(bool(comp.get("reason")), "fragment compile scope needs reason")
            else:
                check(comp.get("clean") in {"pass", "warning"}, "clean project must have compiled")
                check(comp.get("input") in {"pass", "warning", "fail"}, "input compile must have run")
                for field in ("clean_log", "input_log"):
                    rel = comp.get(field, "")
                    check(rel.startswith("qa/"), "compile log must be in qa/")
                    path = safe_file(root, rel)
                    check(hashes.get(rel) == digest(path), "compile log hash missing/mismatch")
        return {"ok": not errors, "errors": errors, "case_id": meta.get("case_id"), "counts": counts, "sealed_checks": sealed, "semantic_validation": "requires human review"}
    except (ValueError, TypeError, KeyError, OSError, AttributeError) as exc:
        errors.append(type(exc).__name__ + ": " + str(exc))
        return {"ok": False, "errors": errors, "sealed_checks": sealed}


def export_case(case_dir, destination, sealed=False):
    root = Path(case_dir).resolve()
    meta = read_json(root / "case.json")
    if meta.get("split") in {"holdout", "reserve"} and not sealed:
        raise ValueError("holdout/reserve export requires --sealed")
    report = validate(root, sealed=sealed)
    if not report["ok"]:
        raise ValueError("validation failed: " + "; ".join(report["errors"]))
    dest = Path(destination).resolve()
    if dest == root or root in dest.parents:
        raise ValueError("sandbox must be outside the source case")
    if dest.exists():
        raise ValueError("destination must be new; refusing to merge/overwrite")
    dest.mkdir(parents=True)
    exported = []
    for rel in meta["solver_files"]:
        local = PurePosixPath(rel).relative_to("input")
        target = dest.joinpath(*local.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe_file(root, rel), target)
        exported.append(local.as_posix())
    return {"ok": True, "exported_files": exported, "destination": str(dest), "note": "Only allowlisted inputs copied. Human leakage audit and solver isolation still required."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("validate", "export"):
        p = sub.add_parser(command)
        p.add_argument("case_dir")
        if command == "export":
            p.add_argument("destination")
        p.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    try:
        result = validate(args.case_dir, args.sealed) if args.command == "validate" else export_case(args.case_dir, args.destination, args.sealed)
    except (ValueError, OSError) as exc:
        result = {"ok": False, "errors": [str(exc)]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
