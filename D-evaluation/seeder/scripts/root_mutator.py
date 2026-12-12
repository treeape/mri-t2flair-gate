"""Atomic linked-span mutation from a frozen original; no semantic approval or family relabeling."""
import hashlib

def mutate(files,roots,writable):
    spans={};ids=set();ledger=[]
    for root in roots:
        if not root['id'] or root['id'] in ids:raise ValueError('Unique root identifiers required')
        ids.add(root['id'])
        if not root['edits']:raise ValueError('Root requires edits')
        for edit in root['edits']:
            name=edit['file'];old=edit['before'];new=edit['after'];count=edit['occurrences']
            if name not in writable or name not in files:raise ValueError('Mutation outside declared manuscript scope')
            if not old or old==new or type(count) is not int or count<1:raise ValueError('Explicit nontrivial mutation and occurrence count required')
            source=files[name];start=0;found=[]
            while True:
                pos=source.find(old,start)
                if pos<0:break
                found.append((pos,pos+len(old)));start=pos+len(old)
            if len(found)!=count:raise ValueError('Frozen anchor multiplicity mismatch')
            for a,b in found:
                if any(max(a,x)<min(b,y) for x,y,_,_,_ in spans.get(name,[])):raise ValueError('Overlapping mutations make root attribution/order ambiguous')
                spans.setdefault(name,[]).append((a,b,new,old,root['id']))
    result=dict(files)
    for name,edits in spans.items():
        original=files[name];changed=original
        for a,b,new,old,rid in sorted(edits,reverse=True):changed=changed[:a]+new+changed[b:]
        result[name]=changed;ledger.append(dict(file=name,before_sha256=hashlib.sha256(original.encode()).hexdigest(),after_sha256=hashlib.sha256(changed.encode()).hexdigest(),edits=[dict(start=a,end=b,before=old,after=new,root_id=rid) for a,b,new,old,rid in sorted(edits)]))
    return dict(files=result,private_mutation_ledger=ledger,root_count=len(ids),semantic_review='pending',family_policy='All variants retain the original family and split; this ledger must not enter solver inputs')
