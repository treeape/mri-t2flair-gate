"""Mechanical hard-case QA. Coverage and clean edits are evidence, not a semantic quality certificate."""
import argparse,csv,difflib,json,re
from pathlib import Path
from case_tools import validate,read_json

def changed_anchor(before,after,quote):
    if before.count(quote)!=1:return False
    start=before.index(quote);end=start+len(quote)
    return any(tag!='equal' and (start<=a<=end if a==b else max(start,a)<min(end,b))
               for tag,a,b,c,d in difflib.SequenceMatcher(None,before,after,autojunk=False).get_opcodes())

def duplicate_repair_location_sets(items):
    """Curation hold, not proof that every co-located error is identical."""
    seen={};pairs=[]
    for item in items:
        if item['kind']!='REPAIR':continue
        key=tuple(sorted({(loc['file'],loc['quote']) for loc in item['locations']}))
        if not key:continue
        if key in seen:pairs.append(dict(first=seen[key],second=item['id'],identical_locations=len(key)))
        else:seen[key]=item['id']
    return pairs

def audit(case):
    case=Path(case);structural=validate(case);meta=read_json(case/'case.json');gold=read_json(case/'gold.json')
    catalog=Path(__file__).resolve().parents[1]/'references/error_catalog_96.csv'
    with catalog.open(encoding='utf-8-sig') as f:known={r['id']:r for r in csv.DictReader(f)}
    rows=[];errors=list(structural['errors']);coverage={};preservation=[]
    overlaps=duplicate_repair_location_sets(gold['items'])
    for pair in overlaps:
        errors.append('REPAIR items share identical location sets: '+pair['first']+'/'+pair['second']+
          '. Merge one cause into one item with multiple catalog_ids, or precisely anchor distinct errors and independently verify their independence; prose saying count as one cannot override two items.')
    for item in gold['items']:
        tags=item.get('catalog_ids',[item['taxonomy_id']]);locations=[]
        for t in tags:
            if t not in known:errors.append('Unknown catalog ID '+t)
            coverage.setdefault(t,[]).append(dict(root_id=item['id'],kind=item['kind']))
        for loc in item['locations']:
            n=loc['file'];p=case/n;clean=case/('clean/'+n[len('input/'):]) if n.startswith('input/') else None
            if p.suffix not in ('.tex','.bib') or clean is None or not clean.exists():
                locations.append(dict(file=n,source_comparison='not_applicable'));continue
            before=p.read_text(encoding='utf-8-sig');after=clean.read_text(encoding='utf-8-sig')
            edit=changed_anchor(before,after,loc['quote'])
            locations.append(dict(file=n,clean_has_local_edit=edit,original_quote_retained_in_clean=loc['quote'] in after))
            if item['kind']=='REPAIR' and not edit:errors.append('REPAIR location has no clean edit: '+item['id']+' '+n)
        rows.append(dict(root_id=item['id'],kind=item['kind'],catalog_ids=tags,locations=locations))
    for n in meta['solver_files']:
        if Path(n).suffix not in ('.tex','.bib'):continue
        clean=case/('clean/'+n[len('input/'):])
        if not clean.exists():continue
        a=(case/n).read_text(encoding='utf-8-sig');b=clean.read_text(encoding='utf-8-sig')
        match=sum(m.size for m in difflib.SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks())
        preservation.append(dict(file=n,original_characters=len(a),matching_characters=match,preserved_fraction=match/len(a) if a else None))
    counts={k:sum(i['kind']==k for i in gold['items']) for k in ['REPAIR','AUTHOR_TODO','KEEP']}
    targets=meta.get('design',{}).get('catalog_ids',[])
    if targets and counts['KEEP']<3:errors.append('Hard-case blueprint requires >=3 substantive KEEP candidates')
    if set(targets)-set(coverage):errors.append('Missing target concepts: '+','.join(sorted(set(targets)-set(coverage))))
    return dict(ok=not errors,errors=errors,counts=counts,coverage=coverage,roots=rows,preservation=preservation,duplicate_repair_location_sets=overlaps,
      linked_repair_roots=sum(i['kind']=='REPAIR' and len(i['locations'])>1 for i in gold['items']),
      semantic_approval=False,human_approval=False,difficulty_measured=False,
      limits='Passing verifies structural evidence and local clean edits only. KEEP wording changes require semantic review; high character preservation is not quality. Empirical difficulty requires frozen solvers and separate outcome review.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('output');a=p.parse_args();r=audit(a.case)
    with Path(a.output).open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(ok=r['ok'],errors=r['errors'],counts=r['counts']),ensure_ascii=False));raise SystemExit(0 if r['ok'] else 1)
