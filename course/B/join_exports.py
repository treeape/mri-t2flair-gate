"""Combine two fresh P4 groups. The new archive has its own hash and provenance."""
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import argparse, json, hashlib

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def require(value,message):
    if not value:
        raise ValueError(message)

def join(gpu,dni,dest):
    side=Path(str(dest)+".sha256")
    require(not dest.exists() and not side.exists(),"Choose a new output")
    cfg=json.loads(Path("results/test/verified_delivery.json").read_bytes())
    runs=set(cfg["exports"])
    matched={n for n in runs if n.endswith("_a0.7364104020")}
    ids=json.loads(Path("data/split.json").read_bytes())["test"]
    require(len(runs)==9 and len(matched)==1 and len(ids)==73,"Wrong reference")
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(str(dest)+".partial")
    fields=("g3_freeze_commit","g3_freeze_tag_sha","eval_config_sha256","test_ids_sha256","split_sha256","proc_v1_tar_sha256","split")
    merged={k:cfg[k] for k in fields}
    merged.update(cases=ids,runs={},source_archives={},prediction_count=657,array_count=803)
    with ZipFile(temp,"x",compression=ZIP_STORED) as out:
        for group,path,expected in (("gpu",gpu,runs-matched),("dni",dni,matched)):
            h=digest(path)
            require(Path(str(path)+".sha256").read_text("utf-8-sig").split()==[h,path.name],"Group digest or filename mismatch")
            merged["source_archives"][group]={"sha256":h,"bytes":path.stat().st_size}
            with ZipFile(path) as src:
                m=json.loads(src.read("verification.json"))
                require(all(m[k]==cfg[k] for k in fields) and m["cases"]==ids,"Incorrect split or freeze")
                require(m["g3_freeze_time"]==cfg["g3_freeze_time"],"Freeze timestamp mismatch")
                require(set(m["runs"])==expected and m["prediction_count"]==len(expected)*73,"Incorrect group")
                merged["g3_freeze_time"]=m["g3_freeze_time"]
                names={"verification.json"}
                for run,records in m["runs"].items():
                    require(set(records)==set(ids),"Incorrect case IDs")
                    merged["runs"][run]=records
                    meta=f"preds/{run}/run_meta.json"
                    raw=src.read(meta)
                    require(json.loads(raw)["ckpt_sha256"]==cfg["exports"][run]["ckpt_sha256"],"Incorrect checkpoint")
                    names.add(meta)
                    out.writestr(meta,raw)
                    for case in ids:
                        name=f"preds/{run}/test/{case}.npz"
                        data=src.read(name)
                        require(len(data)==records[case]["bytes"] and hashlib.sha256(data).hexdigest()==records[case]["sha256"],name)
                        names.add(name)
                        out.writestr(name,data)
                require(len(src.namelist())==len(names) and set(src.namelist())==names,"Unexpected archive entries")
        out.writestr("verification.json",json.dumps(merged,indent=2)+"\n")
    temp.rename(dest)
    with side.open("x",encoding="utf8") as file:
        file.write(digest(dest)+"  "+dest.name+"\n")
    print("Combined 657 predictions. Validate the new file with replay.py intake --new-export.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("gpu","dni","dest"):
        parser.add_argument(key,type=Path)
    join(**vars(parser.parse_args()))
