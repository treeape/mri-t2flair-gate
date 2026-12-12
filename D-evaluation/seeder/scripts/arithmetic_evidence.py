"""Exact fact-packet bindings for numerical QA; does not evaluate arithmetic."""
import argparse,json
from pathlib import Path

def audit(check,context,other_inputs=None):
    """Legacy one quote or several exact fragments, all in the frozen fact packet."""
    errors=[];rows=[];other_inputs=other_inputs or {}
    if not isinstance(context,str):raise TypeError('Fact packet must be text')
    fields=[key for key in ['evidence_quote','evidence_quotes'] if key in check]
    if len(fields)!=1:
        return dict(ok=False,errors=['Supply exactly one of evidence_quote or evidence_quotes'],bindings=[],arithmetic_checked=False)
    quotes=[check['evidence_quote']] if fields[0]=='evidence_quote' else check['evidence_quotes']
    if not isinstance(quotes,list) or not quotes:
        return dict(ok=False,errors=['Evidence fragments must be a nonempty array'],bindings=[],arithmetic_checked=False)
    for i,quote in enumerate(quotes):
        if not isinstance(quote,str) or not quote.strip():
            errors.append('Evidence fragment '+str(i)+' is empty or is not text')
            rows.append(dict(index=i,bound=False,other_input_matches=[]));continue
        found=quote in context
        alternative=[name for name,content in other_inputs.items() if isinstance(content,str) and quote in content]
        rows.append(dict(index=i,bound=found,source='input/context.md',other_input_matches=alternative))
        if not found:
            message='Evidence fragment '+str(i)+' must be an exact substring of input/context.md (the frozen fact packet)'
            if alternative:message+='; found only/instead in other supplied input(s): '+', '.join(alternative)
            errors.append(message)
    return dict(ok=not errors,errors=errors,bindings=rows,arithmetic_checked=False,
        limit='Exact quotation establishes provenance only; independently check operands, definitions, authority and numerical result')

def main():
    p=argparse.ArgumentParser();p.add_argument('packet');p.add_argument('new_output');a=p.parse_args()
    data=json.loads(Path(a.packet).read_text(encoding='utf-8-sig'))
    rows=[audit(c,data['context'],data.get('other_inputs')) for c in data['checks']]
    result=dict(ok=all(r['ok'] for r in rows),checks=rows,arithmetic_checked=False,human_approval=False)
    with Path(a.new_output).open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    raise SystemExit(0 if result['ok'] else 1)

if __name__=='__main__':main()
