"""Explicit claim-purpose/authority graph. Never decide truth by newest date or majority vote."""
def resolve(p):
    sources=p['sources'];ids=[s['id'] for s in sources]
    if not sources or len(ids)!=len(set(ids)):raise ValueError('Unique nonempty sources required')
    index={s['id']:s for s in sources};edges={s['id']:s.get('supersedes',[]) for s in sources}
    if any(t not in index for v in edges.values() for t in v):raise ValueError('Supersession points to unknown source')
    def descendants(i,stack=()):
        if i in stack:raise ValueError('Authority cycle; resolve externally')
        found=set()
        for t in edges[i]:found.add(t);found.update(descendants(t,stack+(i,)))
        return found
    reach={i:descendants(i) for i in ids};out=[]
    for claim in p['claims']:
        key=claim['key'];purpose=claim['purpose'];eligible=[s for s in sources if s['purpose']==purpose and key in s['facts']]
        active=[s for s in eligible if not any(s['id'] in reach[t['id']] for t in eligible)]
        if not active:out.append(dict(key=key,purpose=purpose,status='unknown_no_applicable_source',value=None,active_sources=[]));continue
        values=[s['facts'][key] for s in active]
        # Facts are explicitly structured value/unit/population/timepoint bundles;
        # compare the whole fact, not only an attractive numerical value.
        if any(not isinstance(v,dict) or not all(k in v for k in ('value','unit','population','timepoint')) for v in values):raise ValueError('Fact must state value, unit, population and timepoint')
        same=all(v==values[0] for v in values)
        out.append(dict(key=key,purpose=purpose,status='resolved_from_declared_authority' if same else 'conflict_requires_decisive_record',value=values[0] if same else None,active_sources=[s['id'] for s in active],candidate_facts=values))
    return dict(claims=out,source_authenticity_verified=False,scope='Only explicit supplied authority and purpose; planned protocol is not evidence of executed method. No newest-wins or majority-vote inference.')
