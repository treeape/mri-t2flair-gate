"""Explicit structured-evidence contracts, not a natural-language medical judge.
Inputs and semantic annotations must be independently justified. Passing cannot
authenticate records or establish manuscript truth. Unknown data never default
to a scientific conclusion. No filesystem/network access from these functions.
"""
import collections,hashlib,json,math,re,itertools,difflib

def finite(x):
    if type(x) not in (int,float) or not math.isfinite(x):raise ValueError('Finite numeric input required')
    return float(x)
def require(ok,message):
    if not ok:raise ValueError(message)
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def signature(x):return hashlib.sha256(canon(x).encode('utf-8')).hexdigest()


def decisive_field_changes(p):
    changes=[]
    def walk(a,b,path):
        if isinstance(a,dict) and isinstance(b,dict):
            for k in sorted(set(a)|set(b)):
                child=path+'/'+k
                if k not in a or k not in b:changes.append(child)
                else:walk(a[k],b[k],child)
        elif a!=b:changes.append(path)
    walk(p['before'],p['after'],'')
    allowed=set(p['allowed_paths']);unexpected=set(changes)-allowed
    return {'changed_paths':changes,'unexpected':sorted(unexpected),'controlled_switch':bool(changes) and not unexpected}


def shared_manuscript_family(p):
    variants=p['variants'];require(len(variants)>=2,'At least two variants required')
    require(len({v['id'] for v in variants})==len(variants),'Duplicate variant')
    base=variants[0]['sources'];require(base,'Empty manuscript')
    differences=[]
    for v in variants[1:]:
        for path in sorted(set(base)|set(v['sources'])):
            if base.get(path)!=v['sources'].get(path):differences.append({'variant':v['id'],'file':path})
    return {'same_manuscript':not differences,'differences':differences}


def possible_world_actions(p):
    worlds=p['possible_values'];require(worlds,'Explicit admissible worlds required')
    distinct={canon(x):x for x in worlds}
    if len(distinct)==1:
        value=next(iter(distinct.values()));return {'action':'KEEP' if canon(p['manuscript_value'])==canon(value) else 'REPAIR','identifiable':True,'admissible_values':[value]}
    return {'action':'AUTHOR_TODO' if p['requires_unique_value'] else 'CONDITIONAL_REPORT','identifiable':False,'admissible_values':[distinct[k] for k in sorted(distinct)]}


def oracle_source_lineage(p):
    nodes={r['id']:r for r in p['nodes']};require(len(nodes)==len(p['nodes']),'Duplicate evidence node')
    visiting=set();leaves=set()
    def visit(k):
        require(k in nodes and k not in visiting,'Missing source or cycle');visiting.add(k)
        r=nodes[k]
        if not r['parents']:leaves.add(k)
        for parent in r['parents']:visit(parent)
        visiting.remove(k)
    visit(p['oracle']);bad_sources=sorted(k for k in leaves if nodes[k]['role']!='visible_frozen_fact')
    return {'independent_of_answer_and_claim':not bad_sources,'leaf_sources':sorted(leaves),'unacceptable_sources':bad_sources}


def mutation_root_overlaps(p):
    spans=p['spans'];collisions=[]
    for r in spans:require(type(r['start']) is int and type(r['end']) is int and 0<=r['start']<=r['end'],'Invalid span')
    for a,b in itertools.combinations(spans,2):
        if a['root']==b['root'] or a['file']!=b['file']:continue
        overlap=max(a['start'],b['start'])<min(a['end'],b['end'])
        if a['start']==a['end']:overlap=b['start']<=a['start']<=b['end']
        if b['start']==b['end']:overlap=a['start']<=b['start']<=a['end']
        if overlap:collisions.append(sorted([a['root'],b['root']]))
    return sorted([list(t) for t in {tuple(c) for c in collisions}])


def unregistered_edits(p):
    a,b=p['before'],p['after'];spans=p['allowed_original_spans']
    require(all(type(s) is int and type(e) is int and 0<=s<=e<=len(a) for s,e in spans),'Invalid original span')
    uncovered=[]
    for tag,i,j,x,y in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        if tag=='equal':continue
        if not any(s<=i and j<=e for s,e in spans):uncovered.append({'kind':tag,'start':i,'end':j})
    return {'covered':not uncovered,'unregistered':uncovered}


def lineage_partition_check(p):
    rows=p['cases'];index={r['id']:r for r in rows};require(len(index)==len(rows),'Duplicate case')
    parent={k:k for k in index}
    def find(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    for r in rows:
        for old in r['parents']:
            require(old in index,'Missing ancestor');parent[find(r['id'])]=find(old)
    groups={}
    for r in rows:groups.setdefault(find(r['id']),[]).append(r)
    conflicts=[sorted(x['id'] for x in group) for group in groups.values() if len({x['partition'] for x in group})>1]
    return {'ok':not conflicts,'cross_partition_components':sorted(conflicts)}


def family_balanced_weights(p):
    rows=p['cases'];require(rows and len({r['id'] for r in rows})==len(rows),'Distinct nonempty cases')
    counts=collections.Counter(r['family'] for r in rows);n=len(counts)
    return {r['id']:1/(n*counts[r['family']]) for r in rows}


def two_axis_outcome(p):
    semantic=p['semantic'];coverage=p['coverage']
    require(semantic in ['correct','partial','wrong','unverified'],'Unknown semantic state')
    require(coverage in ['complete','incomplete','unverified'],'Unknown coverage state')
    state='complete' if semantic=='correct' and coverage=='complete' else 'unverified' if 'unverified' in [semantic,coverage] else 'wrong' if semantic=='wrong' else 'partial'
    return {'semantic':semantic,'coverage':coverage,'outcome':state}


def rubric_alternative_truth_table(p):
    universe=set(p['tested_solutions']);valid=set(p['independently_valid']);accepted=set(p['rubric_accepts'])
    require(universe and valid<=universe and accepted<=universe,'Solutions outside tested universe')
    return {'false_rejections':sorted(valid-accepted),'false_acceptances':sorted(accepted-valid),'passes':valid==accepted}


def condition_payload_audit(p):
    expected=p['allowed_files'];received=p['received_files'];require(expected,'Empty allowed packet')
    extras=set(received)-set(expected);missing=set(expected)-set(received)
    changed=[n for n in set(expected)&set(received) if expected[n]!=received[n]]
    return {'isolated_packet':not extras and not missing and not changed,'extra_files':sorted(extras),'missing_files':sorted(missing),'changed_files':sorted(changed)}


def nuisance_shortcuts(p):
    rows=p['rows'];require(rows,'No rows');fields=set(rows[0]['nuisance'])
    require(all(set(r['nuisance'])==fields for r in rows),'Inconsistent nuisance schema')
    flagged=[]
    for key in sorted(fields):
        groups={}
        for r in rows:groups.setdefault(canon(r['nuisance'][key]),[]).append(r)
        if len(groups)<2 or len(groups)>=len(rows):continue
        if all(len({r['action'] for r in group})==1 and len({r['family'] for r in group})>=2 for group in groups.values()):flagged.append(key)
    return {'perfect_cross_family_shortcuts':flagged,'hardness_established':False}


def masking_proof_preservation(p):
    available=set(p['available_after_mask']);protected=p['protected_proofs'];target=p['target_proofs']
    require(target and all(proofs for proofs in protected.values()),'Explicit nonempty proof alternatives')
    lost=sorted(k for k,proofs in protected.items() if not any(set(proof)<=available for proof in proofs))
    survives=any(set(proof)<=available for proof in target)
    return {'lost_protected_claims':lost,'target_still_identifiable':survives,'valid_missing_condition':not lost and not survives}


def paired_median_estimands(p):
    before=p['before'];after=p['after'];require(before and set(before)==set(after),'Complete matched unit IDs required')
    def median(values):
        x=sorted(finite(v) for v in values);n=len(x)
        return x[n//2] if n%2 else (x[n//2-1]+x[n//2])/2
    deltas=[finite(after[k])-finite(before[k]) for k in before]
    return {'median_paired_change':median(deltas),'difference_marginal_medians':median(after.values())-median(before.values()),'mean_change':round(sum(deltas)/len(deltas),12)}


def linear_box_bounds(p):
    require(p.get('feasible_set')=='cartesian','Explicit Cartesian feasible set required; coupled bounds need a different oracle')
    rows=p['terms'];require(rows,'Empty functional');lo=hi=finite(p['offset'])
    for r in rows:
        a,b,c=map(finite,[r['lower'],r['upper'],r['coefficient']]);require(a<=b,'Inverted bound')
        low,high=sorted([a*c,b*c]);lo+=low;hi+=high
    return {'lower':round(lo,12),'upper':round(hi,12),'point_identified':abs(hi-lo)<=1e-12,'assumption':'Cartesian feasible set explicitly supplied'}


def catalog_family_coverage(p):
    catalog=set(p['catalog']);require(catalog,'Empty catalog');out={k:{a:set() for a in ['REPAIR','AUTHOR_TODO','KEEP']} for k in catalog}
    for r in p['roots']:
        require(r['kind'] in ['REPAIR','AUTHOR_TODO','KEEP'] and set(r['categories'])<=catalog,'Unknown taxonomy/action')
        for key in set(r['categories']):out[key][r['kind']].add(r['family'])
    return {k:{a:len(f) for a,f in out[k].items()} for k in sorted(out)}


def incident_dependency_attribution(p):
    graph={k:[] for k in p['nodes']}
    require(len(graph)==len(p['nodes']),'Duplicate node')
    for a,b in p['edges']:
        require(a in graph and b in graph,'Unknown edge');graph[a].append(b)
    origins={k:set() for k in graph}
    for root in p['introduced_roots']:
        require(root in graph,'Unknown root');todo=[root];seen=set()
        while todo:
            k=todo.pop()
            if k in seen:continue
            seen.add(k);origins[k].add(root);todo+=graph[k]
    require(set(p['incidents'])<=set(graph),'Unknown incident')
    return [{'incident':k,'possible_introducing_roots':sorted(origins[k]),'unattributed':not origins[k]} for k in sorted(set(p['incidents']))]


def family_publish_preflight(p):
    expected=set(p['expected_ids']);rows=p['cases'];require(expected and len({r['id'] for r in rows})==len(rows),'Distinct nonempty family roster')
    reasons=[]
    if {r['id'] for r in rows}!=expected:reasons.append('incomplete_roster')
    if len({r['family'] for r in rows})!=1:reasons.append('mixed_families')
    for r in rows:
        if r['source_hash']!=r['qa_source_hash']:reasons.append(r['id']+':stale_QA')
        if r['input_compile']!='pass' or r['reference_compile']!='pass':reasons.append(r['id']+':compile_not_pass')
        if r['model_qa']!='usable_pending_human':reasons.append(r['id']+':QA_not_usable')
    return {'development_publish_eligible':not reasons,'reasons':sorted(reasons),'formal_sealed':False,'human_approved':False}


def difficulty_evidence_status(p):
    require(type(p['required_failures']) is int and p['required_failures']>=2,'Repeated-failure threshold must be preregistered >=2')
    ids=[r['id'] for r in p['attempts']];require(len(ids)==len(set(ids)),'Duplicate difficulty attempt')
    valid=[];disputed=False
    for r in p['attempts']:
        if r['case_hash']!=p['case_hash'] or r['solver_hash']!=p['solver_hash']:continue
        if r['status']!='valid_output':continue
        if r['judgment']=='disputed':disputed=True;continue
        if r['review_bound']:valid.append(r)
    failures=sum(r['judgment']=='failure' for r in valid)
    if not p['case_QA_usable']:state='invalid_or_unreviewed_case'
    elif disputed:state='contested'
    elif failures>=p['required_failures']:state='repeated_failure_observed'
    elif failures:state='single_failure_observed'
    elif valid:state='calibration_all_observed_pass'
    else:state='difficulty_unmeasured'
    return {'state':state,'valid_attempts':len(valid),'failures':failures,'human_certified':False}


def renaming_invariance(p):
    old=p['before'];new=p['after'];mapping=p['mapping']
    require(set(mapping)==set(old['nodes']) and len(set(mapping.values()))==len(mapping),'Explicit bijective node mapping')
    expected_nodes={mapping[k]:v for k,v in old['nodes'].items()}
    expected_edges=sorted([mapping[a],mapping[b]] for a,b in old['edges'])
    return {'isomorphic_under_declared_rename':expected_nodes==new['nodes'] and expected_edges==sorted(new['edges']),'independent_new_family':False}


def solver_exposure_history(p):
    contaminated=[]
    for event in p['events']:
        if event['context_id']!=p['solver_context'] or event['family']!=p['family']:continue
        if event['role'] in ['gold','clean_reference','rubric_QA','scored_output','sibling_answer']:contaminated.append(event['event_id'])
    require(len({e['event_id'] for e in p['events']})==len(p['events']),'Duplicate exposure event')
    return {'known_answer_exposure':bool(contaminated),'events':sorted(contaminated),'provider_training_blindness_established':False}


def selection_bias_audit(p):
    planned=set(p['planned']);rows=p['decisions'];require(len({r['id'] for r in rows})==len(rows),'Duplicate selection decision')
    require({r['id'] for r in rows}<=planned,'Unplanned case')
    biased=sorted(r['id'] for r in rows if r['outcomes_seen'] and r['reason'] in ['solver_passed','solver_failed','preferred_ranking'])
    missing=sorted(planned-{r['id'] for r in rows})
    return {'outcome_selected_cases':biased,'missing_decisions':missing,'no_recorded_outcome_selection':not biased and not missing}


def reconcile_review_axes(p):
    a,b=p['first'],p['second'];axes=['semantic','coverage','new_error']
    require(set(a)==set(b)==set(axes),'Complete review axes required')
    agreement={k:a[k]==b[k] for k in axes}
    return {'agreement':agreement,'consensus':{k:a[k] if agreement[k] else None for k in axes},'needs_adjudication':[k for k in axes if not agreement[k]],'human_adjudicated':False}


def mutation_kill_matrix(p):
    controls=p['baseline_controls'];require(controls and all(type(v) is bool for v in controls.values()),'Boolean control results required')
    require(p['mutants'],'At least one substantive mutant required')
    survivors=[];killed={}
    for name,results in p['mutants'].items():
        require(set(results)==set(controls) and all(type(v) is bool for v in results.values()),'Same executed controls required')
        failures=sorted(k for k in controls if controls[k] and not results[k]);killed[name]=failures
        if not failures:survivors.append(name)
    return {'baseline_pass':all(controls.values()),'surviving_mutants':sorted(survivors),'killing_controls':killed,'test_strength_pass':all(controls.values()) and not survivors}


def interaction_coverage(p):
    targets={tuple(sorted(pair)) for pair in p['target_pairs']}
    require(all(len(pair)==2 and pair[0]!=pair[1] for pair in targets),'Distinct two-mechanism interactions required')
    coverage={pair:set() for pair in targets}
    for row in p['cases']:
        mechanisms=set(row['mechanisms'])
        for pair in row['declared_interactions']:
            require(len(pair)==2 and set(pair)<=mechanisms and pair[0]!=pair[1],'Interaction must be justified among present mechanisms')
            key=tuple(sorted(pair))
            if key in coverage:coverage[key].add(row['family'])
    return [{'pair':list(pair),'independent_families':len(coverage[pair])} for pair in sorted(coverage)]


OPERATIONS = ['decisive_field_changes', 'shared_manuscript_family', 'possible_world_actions', 'oracle_source_lineage', 'mutation_root_overlaps', 'unregistered_edits', 'lineage_partition_check', 'family_balanced_weights', 'two_axis_outcome', 'rubric_alternative_truth_table', 'condition_payload_audit', 'nuisance_shortcuts', 'masking_proof_preservation', 'paired_median_estimands', 'linear_box_bounds', 'catalog_family_coverage', 'incident_dependency_attribution', 'family_publish_preflight', 'difficulty_evidence_status', 'renaming_invariance', 'solver_exposure_history', 'selection_bias_audit', 'reconcile_review_axes', 'mutation_kill_matrix', 'interaction_coverage']

if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=OPERATIONS);parser.add_argument('packet');parser.add_argument('output')
    args=parser.parse_args();data=json.loads(Path(args.packet).read_text(encoding='utf-8-sig'))
    try:result={'status':'checked','result':globals()[args.operation](data),'human_approved':False,'scientific_truth_certified':False}
    except (ValueError,KeyError,TypeError) as error:result={'status':'invalid_packet','error':str(error),'human_approved':False,'scientific_truth_certified':False}
    with Path(args.output).open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    raise SystemExit(0 if result['status']=='checked' else 2)
