"""Step 1 of the audit: read every image + label, store sizes, dHash, MD5 and boxes in a JSON file.
Usage: python audit.py <dataset_root> <out.json>"""
import os, sys, json, hashlib
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
R = sys.argv[1]

def proc(args):
    split, fn = args
    ip = os.path.join(R,split,'images',fn)
    lp = os.path.join(R,split,'labels',os.path.splitext(fn)[0]+'.txt')
    im = Image.open(ip); W,H = im.size
    g = im.convert('L').resize((9,8))
    a = np.asarray(g,dtype=np.int16); dh = (a[:,1:]>a[:,:-1]).flatten()
    dhash = ''.join('1' if x else '0' for x in dh)
    md5 = hashlib.md5(open(ip,'rb').read()).hexdigest()
    boxes=[]; bad=[]
    if os.path.exists(lp):
        for ln,line in enumerate(open(lp)):
            p=line.split()
            if not p: continue
            if len(p)!=5: bad.append(('not5cols',ln,len(p))); continue
            c=int(float(p[0])); x,y,w,h=map(float,p[1:])
            boxes.append((c,x,y,w,h))
    else: bad.append(('nolabelfile',))
    return dict(split=split,fn=fn,W=W,H=H,dhash=dhash,md5=md5,boxes=boxes,bad=bad)

if __name__ == '__main__':
    jobs=[(s,f) for s in ['train','valid','test'] for f in sorted(os.listdir(os.path.join(R,s,'images')))]
    with ProcessPoolExecutor(12) as ex: recs=list(ex.map(proc,jobs,chunksize=64))
    json.dump(recs,open(sys.argv[2],'w'))
    print(len(recs))
