"""Compare supplied bibliographic identities without inferring claim support."""
import re,unicodedata
from difflib import SequenceMatcher

def doi(value):
    if value is None:return None
    value=re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)','',value.strip(),flags=re.I).lower()
    # Do not strip terminal punctuation: it can be part of a legitimate DOI.
    if not re.fullmatch(r'10\.\d{4,9}/\S+',value):raise ValueError('Unresolved DOI syntax; do not silently repair')
    return value

def title(value):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',value).casefold()))

def identity(claimed,retrieved):
    a=doi(claimed.get('doi'));b=doi(retrieved.get('doi'))
    x=title(claimed.get('title',''));y=title(retrieved.get('title',''))
    conflicts=[]
    if a and b and a!=b:conflicts.append('doi_conflict')
    if x and y and x!=y:conflicts.append('title_difference_requires_review')
    for key in ('year','first_author'):
        if claimed.get(key) is not None and retrieved.get(key) is not None and str(claimed[key]).casefold()!=str(retrieved[key]).casefold():conflicts.append(key+'_difference_requires_review')
    if conflicts:status='metadata_conflict_requires_review'
    elif a and b and x and y:status='supplied_metadata_consistent'
    else:status='insufficient_identity_evidence'
    return dict(status=status,conflicts=conflicts,title_similarity=SequenceMatcher(None,x,y).ratio() if x and y else None,
        doi_equal=(a==b) if a and b else None,live_lookup_performed=False,claim_support_verified=False,
        publication_status=retrieved.get('publication_status','unknown'),
        warning='A supplied record is not an authenticated lookup. A real DOI and metadata agreement do not establish claim support or absence of retraction.')
