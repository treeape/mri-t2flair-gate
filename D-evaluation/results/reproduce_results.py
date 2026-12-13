"""只使用标准库，离线复算公开提示词与 v0.3.2 在两批稿件上的结果。"""
from pathlib import Path
from statistics import median
from collections import Counter
import csv,json,sys
base=Path(__file__).resolve().parent
def read(name):
 with (base/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
items=read('anonymous_item_ratings');scores=read('case_statistics');timings=read('case_timings');locations=read('edit_locations');replay=read('report_only_replay');transport=read('empty_responses')
assert [len(t) for t in (items,scores,timings,locations,replay)]==[478,80,80,80,80]
assert len({(r['case'],r['method'],r['item'])for r in items})==478
ctx=read('trimmed_context_replay')
assert len(ctx)==80
def get(rows,scope,m):return [x for x in rows if x['case'] in cases and x['method']==m]
def sumcol(rows,name):return sum(int(x[name])for x in rows)
results={}
for scope,n,kinds,start in [('fresh',10,[30,4,26],31),('regression',30,[105,7,67],1),('all',40,[135,11,93],1)]:
 cases=['p%02d'%i for i in range(start,start+n)]
 block={}
 for arm in ['public','c032']:
  group,ts,loc,refs,roots=[get(z,scope,arm)for z in (scores,timings,locations,replay,items)]
  for rows in group,ts,loc,refs:assert sorted(x['case']for x in rows)==cases
  assert len(roots)==sum(kinds)
  s={}
  for typ,total in zip(['REPAIR','AUTHOR_TODO','KEEP'],kinds):
   these=[x for x in roots if x['kind']==typ]
   assert len(these)==total
   counts=Counter(x['status']for x in these)
   confirmed=counts['通过']
   direct=0
   for x in these:
    good=[x['semantic_'+u]=='correct' and x['coverage_'+u]=='complete' for u in '12']
    if all(good):direct+=1
    if x['status']=='通过':assert all(good)
    if x['status']=='未通过':assert not any(good)
   assert confirmed+counts['未通过']+counts['待核']==total
   s[typ]=dict(total=total,confirmed=confirmed,pending=counts['待核'],failed=counts['未通过'],direct=direct,rate=round(100*confirmed/total,2))
  assert s['REPAIR']['confirmed']==sumcol(group,'fixed') and s['KEEP']['confirmed']==sumcol(group,'kept') and s['AUTHOR_TODO']['confirmed']==sumcol(group,'handled')
  for r in group:
   for typ,k in [('REPAIR','fixed'),('KEEP','kept'),('AUTHOR_TODO','handled')]:
    assert sum(x['kind']==typ and x['status']=='通过' and x['case']==r['case']for x in roots)==int(r[k])
  linked=[x for x in roots if x['kind']=='REPAIR'and int(x['locations'])>1]
  failset={x['case']for x in transport if x['role']=='solver'and x['method']==arm and x['case']in cases}
  s.update(n=n,linked=len(linked),linked_pass=sum(x['status']=='通过'for x in linked),linked_direct=sum(all(x['semantic_'+k]=='correct'and x['coverage_'+k]=='complete' for k in '12') for x in linked),
      first_completion=sum(int(x['completed'])for x in ts if x['case']not in failset),completed=sumcol(ts,'completed'),compiles=sum(x['compile']=='pass'for x in ts),
      source_patch_ok=sumcol(ts,'replay'),flat_replay=sumcol(refs,'flat_replay_exact'),location_flags=sumcol(loc,'missing_before'),
      false_positives=[sumcol(group,k)for k in ['fp_1','fp_2']],new_errors=[sumcol(group,k)for k in ['new_1','new_2']],
      median_request=round(median(float(x['request_s'])for x in ts),2),median_workflow=round(median(float(x['workflow_s'])for x in ts),2),manual_changes=sumcol(ts,'manual_changes'),format_failures=sum(x['interface']=='0' for x in ts),partial=sum(x['response']=='partial' for x in ts))
  cr=get(ctx,scope,arm)
  assert sorted(x['case']for x in cr)==cases
  s.update(trim_replay=sumcol(cr,'replay_exact'),ref_flags=sumcol(ts,'bad_refs'),interface=sumcol(ts,'interface'),fallback=sum(bool(x['fallback_after_s']) for x in ts),
      workflow_mean=round(sum(float(x['workflow_s']) for x in ts)/n,2),tokens_in=sumcol(ts,'input_tokens'),tokens_out=sumcol(ts,'output_tokens'))
  block[arm]=s
  print(scope,arm,'确认修正',s['REPAIR'],'缺证据',s['AUTHOR_TODO'],'保留',s['KEEP'],'报告回放',s['flat_replay'])
 if cases:
  dt=lambda c,m:float(next(r['request_s']for r in timings if r['case']==c and r['method']==m))
  delta=[dt(c,'c032')-dt(c,'public')for c in cases]
  block['paired']=dict(median_new_minus_old=round(median(delta),2),new_faster=sum(d<0 for d in delta))
 results[scope]=block
out=base/'summary.json'
if '--generate' in sys.argv:out.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
assert results==json.loads(out.read_text(encoding='utf-8-sig'))
print('478 条逐项判定与 80 份输出核对通过。fresh 为新增题，regression 为回归题。')
