"""Conservative quotation evidence; text fidelity is never source identity or entailment."""
import argparse,hashlib,json,re

def normalized(s):return re.sub(r'\s+',' ',s).strip()

def quotation(packet):
    source=packet['source_text'];quote=packet['quotation'];scope=packet['source_scope']
    if scope not in ('full_text','abstract','excerpt','ocr'):raise ValueError('Explicit source scope required')
    if not isinstance(source,str) or not isinstance(quote,str) or not quote.strip():raise ValueError('Nonempty quotation required')
    s=normalized(source);q=normalized(quote)
    result=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),source_scope=scope,source_identity_verified=False,claim_support_verified=False)
    if packet.get('quotation_type','direct')!='direct':return dict(result,status='semantic_review_required',reason='Paraphrases are not tested as verbatim quotations')
    if q in s:
        start=s.index(q);return dict(result,status='contiguous_text_match',context=s[max(0,start-120):start+len(q)+120],reason='Whitespace-normalized quotation found; surrounding context still matters')
    tokens=re.findall(r'\w+|[^\w\s]',s);qt=re.findall(r'\w+|[^\w\s]',q)
    cursor=0;positions=[]
    for token in qt:
        try:pos=tokens.index(token,cursor)
        except ValueError:positions=[];break
        positions.append(pos);cursor=pos+1
    if positions:
        omitted=[tokens[a+1:b] for a,b in zip(positions,positions[1:]) if b>a+1]
        return dict(result,status='omitted_source_tokens_review_required',omitted_tokens=omitted,reason='An ordered subsequence is not a faithful direct quote; omitted qualifiers or negations can reverse meaning')
    if '…' in q or '...' in q:return dict(result,status='explicit_ellipsis_review_required',reason='Explicit omissions require contextual review, not automatic verification')
    return dict(result,status='not_found_in_supplied_full_text' if scope=='full_text' else 'unresolved_incomplete_or_ocr_source',reason='No automatic conclusion that the reference or quotation was fabricated')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('packet');p.add_argument('output');a=p.parse_args()
    with open(a.packet,encoding='utf-8-sig') as f:r=quotation(json.load(f))
    with open(a.output,'x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
