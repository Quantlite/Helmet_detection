"""Step 3 of the audit: images and boxes per source (filename prefix). Usage: python src.py <recs.json>"""
import json,collections,re,sys
recs=json.load(open(sys.argv[1]))
def src(fn):
    m=re.match(r'(PartA|PartB|part2)_',fn); return m.group(1) if m else 'numeric(SHWD web)'
t=collections.defaultdict(collections.Counter)
for r in recs:
    s=src(r['fn']); t[s]['imgs']+=1
    for b in r['boxes']: t[s]['hat' if b[0]==0 else 'person']+=1
for k,v in t.items(): print(k,dict(v))
print(collections.Counter((src(r['fn']),r['split']) for r in recs))
