"""Bind selected manuscript numeric claims to an allowed raw evidence packet and oracle."""
import argparse,json,math,re
from case_tools import safe_file,read_json,digest
from medical_qa import ORACLES
WORDS=dict(zip('zero one two three four five six seven eight nine ten'.split(),range(11)))

def audit(case,spec):
    meta=read_json(case/'case.json');packet_name=spec['packet_file']
    if packet_name not in meta['solver_files']:raise ValueError('Numeric answer cannot rely on a hidden packet')
    packet=safe_file(case,packet_name);result=ORACLES[spec['oracle']](read_json(packet));checks=[]
    for claim in spec['claims']:
        p=safe_file(case,claim['file']);text=p.read_text(encoding='utf-8-sig');matches=list(re.finditer(claim['pattern'],text));expected=result
        for k in claim['selector']:expected=expected[k]
        if expected is None:checks.append(dict(file=claim['file'],status='unknown_evidence',expected=None));continue
        expected*=claim.get('scale',1);tol=claim['absolute_tolerance']
        if not isinstance(tol,(int,float)) or isinstance(tol,bool) or not math.isfinite(tol) or tol<0:raise ValueError('Explicit finite nonnegative tolerance required')
        values=[]
        for match in matches:
            token=match.group('value');v=WORDS[token.casefold()] if token.casefold() in WORDS else float(token)
            if not math.isfinite(v):raise ValueError('Nonfinite manuscript value')
            values.append(dict(raw=token,value=v,matches_expected=abs(v-expected)<=tol,anchor=match[0],line=text.count('\n',0,match.start())+1))
        state=claim.get('expected_state','consistent');expected_count=claim['occurrences']
        if state not in ('consistent','inconsistent') or type(expected_count) is not int or expected_count<1:raise ValueError('Explicit positive occurrence count/state required')
        ok=len(values)==expected_count and all(v['matches_expected']==(state=='consistent') for v in values)
        checks.append(dict(file=claim['file'],source_sha256=digest(p),expected=expected,expected_state=state,occurrences=values,ok=ok,status='pass' if ok else 'failed_selected_numeric_claim'))
    return dict(ok=bool(checks) and all(c.get('ok') is True for c in checks),oracle=spec['oracle'],packet_sha256=digest(packet),checks=checks,semantic_approval=False,
        limitation='Only explicitly selected numeric claims and raw packet are checked; context consistency, meaning and the remainder of the source need separate review.')

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('spec');p.add_argument('output');a=p.parse_args();r=audit(Path(a.case),read_json(Path(a.spec)))
    with open(a.output,'x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,allow_nan=False,indent=2)
    raise SystemExit(0 if r['ok'] else 1)
