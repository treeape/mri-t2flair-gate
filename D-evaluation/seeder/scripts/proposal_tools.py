"""Stage an entire public fragment proposal before publishing any case to a bank.

Rejected drafts are retained in the staging directory. No formal-case import,
semantic approval, compilation claim or solver export is performed here.
"""
import argparse,json,re,shutil
from pathlib import Path
from case_tools import digest,read_json,validate

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def stage(proposal,destination,split='stress'):
    proposal=Path(proposal);dest=Path(destination)
    if split not in ('dev','stress','public_pilot'):raise ValueError('Public development only')
    if dest.exists():raise ValueError('New staging directory required')
    data=read_json(proposal);cases=data.get('cases')
    if not isinstance(cases,list) or not cases:raise ValueError('Nonempty cases required')
    ids=[c.get('case_id') for c in cases if isinstance(c,dict)]
    if len(ids)!=len(cases) or any(not isinstance(cid,str) or not re.fullmatch(r'[a-z][a-z0-9_-]{1,63}',cid) for cid in ids) or len(set(ids))!=len(ids):raise ValueError('Invalid or duplicate case IDs')
    dest.mkdir(parents=True);shutil.copyfile(proposal,dest/'proposal.json')
    records=[]
    for c in cases:
        root=dest/'cases'/c['case_id'];root.mkdir(parents=True)
        try:
            content={'input/main.tex':c['input_tex'],'input/context.md':c['context'],'clean/main.tex':c['clean_tex']}
            if 'task' in c:content['input/task.md']=c['task']
            for n,value in content.items():
                if not isinstance(value,str) or not value.strip():raise ValueError('Empty/non-text '+n)
                p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf-8')
            mode=c.get('requested_mode','audit-fix')
            if mode not in ('audit-fix','writing-improve'):raise ValueError('Unsupported requested mode')
            save(root/'gold.json',dict(title=c['title'],items=c['items']))
            names=list(content)+['gold.json']
            meta=dict(schema_version=1,version='1.0',case_id=c['case_id'],family_id=c['family_id'],split=split,synthetic=True,scope='fragment',requested_mode=mode,
                solver_files=[n for n in names if n.startswith('input/')],clean_files=['clean/main.tex'],gold_file='gold.json',sha256={n:digest(root/n) for n in names},
                compile=dict(input='not_applicable',clean='not_applicable',expected_input='Fragment auxiliary build not run',reason='Fragment; no full-project compilation claimed'),
                review=dict(status='pending',reviewers=[]),provenance='Synthetic public proposal; structural staging is not semantic or human approval.',generation=dict(proposal_sha256=digest(proposal)))
            save(root/'case.json',meta);report=validate(root)
        except (KeyError,ValueError,TypeError) as exc:report=dict(ok=False,errors=[str(exc)])
        save(root/'structural_validation.json',report);records.append(dict(case_id=c['case_id'],validation=report))
    result=dict(ok=all(r['validation']['ok'] for r in records),cases=records,proposal_sha256=digest(proposal),status='staged_only',human_review=False)
    save(dest/'stage.json',result)
    return result

def publish(staged,bank):
    staged=Path(staged).resolve();bank=Path(bank).resolve()
    record=read_json(staged/'stage.json')
    if not record['ok']:raise ValueError('Rejected batch cannot enter bank')
    if (staged/'publication.json').exists():raise ValueError('Publication already attempted; inspect receipt')
    pairs=[]
    for item in record['cases']:
        cid=item['case_id'];source=staged/'cases'/cid;target=bank/cid
        if source.parent!=staged/'cases' or target.parent!=bank:raise ValueError('Unsafe case ID')
        if not validate(source)['ok']:raise ValueError('Staged case changed or invalid: '+cid)
        if target.exists():raise ValueError('Refuse existing bank case: '+cid)
        pairs.append((source,target))
    bank.mkdir(parents=True,exist_ok=True)
    if bank.is_symlink() or bool(getattr(bank.lstat(),'st_file_attributes',0)&0x400):raise ValueError('Bank link/reparse refused')
    receipt=dict(status='publishing',cases=[p.name for p,t in pairs],promoted=[],human_review=False)
    save(staged/'publication.json',receipt)
    try:
        for source,target in pairs:
            if target.exists():raise ValueError('Destination appeared during publication')
            source.rename(target);receipt['promoted'].append(target.name);save(staged/'publication.json',receipt)
        receipt['status']='published_structurally_valid_pending_review'
    except Exception:
        # Move back only directories this invocation moved; no recursive deletion.
        for source,target in reversed(pairs):
            if target.name in receipt['promoted'] and not source.exists():target.rename(source)
        receipt['status']='failed_rolled_back';save(staged/'publication.json',receipt);raise
    save(staged/'publication.json',receipt)
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('stage');a.add_argument('proposal');a.add_argument('destination');a.add_argument('--split',default='stress')
    b=sub.add_parser('publish');b.add_argument('staged');b.add_argument('bank');a=p.parse_args()
    result=stage(a.proposal,a.destination,a.split) if a.command=='stage' else publish(a.staged,a.bank)
    print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(0 if result.get('ok',True) else 1)
