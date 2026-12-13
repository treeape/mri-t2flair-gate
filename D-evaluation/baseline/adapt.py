"""python adapt.py downloaded-source.txt [output-path]"""
import hashlib,sys
from pathlib import Path
here=Path(__file__).resolve().parent
digest=lambda b:hashlib.sha256(b).hexdigest()
raw=Path(sys.argv[1]).read_bytes()
assert digest(raw)=="d5024c3cd12d1a0efd6c26fee5b92fbf08f5168d0bda24f6d016c5c66516cce6", "Verify the exact upstream revision and unmodified bytes"
s=raw.decode("utf-8-sig").replace("\r\n","\n")
a,b=s.index('## 3.'),s.index('## 4.')
replacement=(here/'section3_replacement.txt').read_text(encoding='utf-8')
out=s[:a]+replacement+s[b:]
assert out[:a]==s[:a] and out[out.index('## 4.'):]==s[b:] and digest(out.encode())=='e226c1fe4bb9faff07868609a0bf66cdccd5c1d720d604757763812564a9b177'
if len(sys.argv)>2:
 with Path(sys.argv[2]).open('xb')as f:f.write(out.encode())
print("Verified. Only section 3 replaced.",digest(out.encode()))
