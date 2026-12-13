"""Run from the root of a full g5 checkout. The helper can live outside the checkout."""
import argparse, csv, hashlib, io, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path
from decimal import Decimal

def git(*cmd):
    return subprocess.check_output(["git", *cmd])

def check(ok, message):
    if not ok:
        raise ValueError(message)

def run(*args, python=sys.executable):
    print("+", python, *args, flush=True)
    subprocess.run([python, *args], check=True)

def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def ref(name):
    return git("show", "g4:results/test/" + name + ".csv")

def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

def compare(out):
    main = rows(git("show","g5:results/reproducibility/G5_main_table_comparison.csv"))
    table = rows((out/"summary.csv").read_bytes())
    keyed = {(r["method"],r["metric"]):r for r in table}
    check(len(table)==len(keyed)==190 and len(main)==82,"Unexpected table size")
    differences=[]
    for r in main:
        row = keyed[r["method"],r["metric"]]
        check(int(row["cases"])==73,"Missing cases")
        differences.append(abs(Decimal(row[r["statistic"]])-Decimal(r["G4_value"])))
    delta = max(differences)
    print("82 main-table cells. Maximum absolute difference from G4:",float(delta))
    test = rows((out/"primary_endpoints.csv").read_bytes())
    check(len(test)==3,"Expected three hypotheses")
    for a,b in zip(rows(ref("primary_endpoints")),test):
        for k in a:
            if k in ("mean_difference","ci_low","ci_high","wilcoxon_W","p_raw","p_holm"):
                check(abs(Decimal(a[k])-Decimal(b[k]))<=Decimal("1e-12"),a["hypothesis"]+" "+k+" differs")
            else:
                check(a[k]==b[k],a["hypothesis"]+" "+k+" differs")
        print(b["hypothesis"], {"支持":"Supported","部分支持":"Partially supported"}[b["decision"]], "Holm p", b["p_holm"])
    check(delta<=Decimal("1e-12"),"Numerical difference above 1e-12. Inspect environment, masks and results.")
    print("Main table and H1-H3 agree with G4 to the stated tolerance.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["summary","intake","full","compare"])
    p.add_argument("--out",type=Path,default=Path("tmp/b_replay"))
    p.add_argument("--tar",type=Path,default=Path("proc_v1.tar"))
    p.add_argument("--zip",type=Path,default=Path("A_to_B_P4_test_predictions.zip"))
    p.add_argument("--new-export",action="store_true",help="Explicitly accept a NEW nine-run re-export with its own digest")
    p.add_argument("--seg",type=Path,default=Path("checkpoints/SEG_flair_s42/best.pt"))
    p.add_argument("--cuda-python",type=Path,help="Optional second Python executable for CUDA mask export")
    a=p.parse_args()
    check(git("rev-parse","HEAD").strip()==b"b4969edefbb887ae0fc0608fe7adb5b71b9f0f43","Use git checkout --detach g5 in a clean clone")
    check(git("rev-parse","g3-freeze^{commit}").strip()==b"769fb5a2cfa98ee2fe06ec1159acf4ed9e0a0f6d","Check g3-freeze")
    subprocess.run(["git","diff","--exit-code","HEAD","--","src","scripts","data","configs"],check=True)
    run("scripts/generate_paper_tables.py","--check")
    out=a.out
    if a.mode=="compare":
        return compare(out)
    out.mkdir(parents=True,exist_ok=False)
    seg=out/"segmentation_per_case.csv"
    if a.mode=="summary":
        (out/"verified_delivery.json").write_bytes(git("show","g4:results/test/verified_delivery.json"))
        for n in ("metrics_per_case","uncertainty_per_case","segmentation_per_case"):
            (out/(n+".csv")).write_bytes(ref(n))
    else:
        evidence=json.loads(git("show","g4:results/test/verified_delivery.json"))
        check(sha(a.tar)==evidence["proc_v1_tar_sha256"],"Unexpected proc_v1.tar")
        if a.new_export:
            print("Independent re-export. The original ZIP digest does not apply. Validating against the freeze and the new sidecar.")
        else:
            check(sha(a.zip)==evidence["archive_sha256"],"Use the original complete nine-run P4 ZIP")
        if a.mode=="full":
            import yaml
            expected=yaml.safe_load(Path("configs/eval_frozen.yaml").read_text("utf8"))
            check(sha(a.seg)==expected["segmentation"]["checkpoint_sha256"],"Incorrect SEG weight")
        proc=out/"proc"
        proc.mkdir()
        ids=json.loads(Path("data/split.json").read_bytes())["test"]
        wanted={"proc/"+c+".npz":proc/(c+".npz") for c in ids}
        with tarfile.open(a.tar,"r:") as src:
            for m in src:
                if m.name in wanted:
                    check(m.isfile(),"Unexpected member")
                    with src.extractfile(m) as f, wanted.pop(m.name).open("xb") as g:
                        shutil.copyfileobj(f,g)
        check(not wanted,"Incomplete test subset")
        delivery=out/"delivery"
        common=["--delivery",delivery,"--proc",proc]
        run("-m","src.eval.p4_delivery",a.zip,Path(str(a.zip)+".sha256"),delivery,"--proc-tar",a.tar,"--proc",proc)
        if a.mode=="intake":
            return
        run("-m","src.eval.p4_eval",*common,"--out",out,"--progress-dir",out/"progress")
        masks=["--masks",out/"masks"]
        run("-m","src.infer.p4_seg_masks","export",*common,*masks,"--ckpt",a.seg,"--batch-size","8",
            "--device","cuda" if a.cuda_python else "cpu",python=a.cuda_python or sys.executable)
        run("-m","src.infer.p4_seg_masks","measure",*common,*masks,"--out",seg)
    run("-m","src.eval.p4_stats","--out",out,"--segmentation",seg)
    if a.mode=="full":
        run("-m","src.eval.p4_figures",*common,"--out",out)
    else:
        sys.path.insert(0,str(Path.cwd()))
        import pandas as pd
        from src.eval.p4_figures import summary_plots
        from src.eval.p4_delivery import frozen_settings
        cfg, *_ = frozen_settings(Path("configs/eval_frozen.yaml"),Path("data/split.json"))
        plots=out/"figures"
        plots.mkdir()
        summary_plots(pd.read_csv(out/"metrics_per_case.csv",float_precision="round_trip"),cfg,plots)
        for plot in sorted(plots.glob("*.png")):
            same = plot.read_bytes() == git("show","g4:results/test/figures/"+plot.name)
            print(plot.name,"identical to G4" if same else "rendering differs from G4")
    compare(out)

if __name__=="__main__":
    os.environ.setdefault("PYTHONUTF8","1")
    main()

