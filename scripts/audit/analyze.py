"""Step 2 of the audit: class balance, box sizes, anomalies, duplicate images.
Usage: python analyze.py <recs.json>"""
import json, collections, sys
import numpy as np
recs=json.load(open(sys.argv[1]))
N={0:'hat',1:'person'}
def iou(a,b):
    ax1,ay1,ax2,ay2=a[1]-a[3]/2,a[2]-a[4]/2,a[1]+a[3]/2,a[2]+a[4]/2
    bx1,by1,bx2,by2=b[1]-b[3]/2,b[2]-b[4]/2,b[1]+b[3]/2,b[2]+b[4]/2
    iw=max(0,min(ax2,bx2)-max(ax1,bx1)); ih=max(0,min(ay2,by2)-max(ay1,by1))
    i=iw*ih; u=a[3]*a[4]+b[3]*b[4]-i
    return i/u if u>0 else 0
print("=== per split ===")
for s in ['train','valid','test']:
    R=[r for r in recs if r['split']==s]
    cc=collections.Counter(b[0] for r in R for b in r['boxes'])
    imgcls=collections.Counter()
    for r in R:
        cs=set(b[0] for b in r['boxes'])
        imgcls['empty' if not cs else ('both' if len(cs)>1 else N.get(list(cs)[0],'?'))]+=1
    nb=[len(r['boxes']) for r in R]
    print(s,len(R),'imgs | boxes',dict((N.get(k,k),v) for k,v in cc.items()),'| imgs by content',dict(imgcls),
          '| boxes/img mean %.1f median %d max %d'%(np.mean(nb),np.median(nb),max(nb)))
print("\n=== image sizes ===")
print(collections.Counter((r['W'],r['H']) for r in recs).most_common(8), 'unique',len(set((r['W'],r['H']) for r in recs)))
print("\n=== bad lines / class ids ===")
print('bad',sum(1 for r in recs if r['bad']), [ (r['fn'],r['bad']) for r in recs if r['bad']][:5])
print('class ids',collections.Counter(b[0] for r in recs for b in r['boxes']))
print("\n=== box size (sqrt area px, original res) ===")
bins=[0,8,16,32,64,96,10**9]
for c in [0,1]:
    sz=np.array([np.sqrt(b[3]*r['W']*b[4]*r['H']) for r in recs for b in r['boxes'] if b[0]==c])
    h=np.histogram(sz,bins)[0]
    print(N[c],len(sz),'median %.1f'%np.median(sz),{f'{bins[i]}-{bins[i+1]}':f'{h[i]} ({100*h[i]/len(sz):.1f}%)' for i in range(len(h))})
    rel=np.array([np.sqrt(b[3]*b[4]) for r in recs for b in r['boxes'] if b[0]==c])
    print('   at 640 input: <16px %.1f%%, <32px %.1f%%'%(100*np.mean(rel*640<16),100*np.mean(rel*640<32)))
print("\n=== anomalies ===")
oob=[];zero=[];aspect=[];huge=[];dup=[];near=[];cross=[]
for r in recs:
    B=r['boxes']
    for b in B:
        x1,y1,x2,y2=b[1]-b[3]/2,b[2]-b[4]/2,b[1]+b[3]/2,b[2]+b[4]/2
        if min(x1,y1)< -0.01 or max(x2,y2)>1.01: oob.append((r['split'],r['fn'],b))
        wpx,hpx=b[3]*r['W'],b[4]*r['H']
        if wpx<3 or hpx<3: zero.append((r['split'],r['fn'],round(wpx,1),round(hpx,1)))
        ar=wpx/max(hpx,1e-6)
        if ar>2.5 or ar<0.4: aspect.append((r['split'],r['fn'],N[b[0]],round(ar,2),round(wpx),round(hpx)))
        if b[3]*b[4]>0.25: huge.append((r['split'],r['fn'],N[b[0]],round(b[3]*b[4],2)))
    for i in range(len(B)):
        for j in range(i+1,len(B)):
            v=iou(B[i],B[j])
            if B[i]==B[j]: dup.append((r['split'],r['fn'],N[B[i][0]]))
            elif v>0.7 and B[i][0]==B[j][0]: near.append((r['split'],r['fn'],N[B[i][0]],round(v,2)))
            elif v>0.5 and B[i][0]!=B[j][0]: cross.append((r['split'],r['fn'],round(v,2)))
for name,L in [('out-of-bounds',oob),('<3px side',zero),('odd aspect (>2.5 or <0.4)',aspect),('box >25% of image',huge),('exact duplicate boxes',dup),('same-class IoU>0.7',near),('hat/person overlap IoU>0.5',cross)]:
    print(f'{name}: {len(L)}  imgs={len(set(x[1] for x in L))}')
    for x in L[:6]: print('    ',x)
print("\n=== duplicate / leaked images ===")
by_md5=collections.defaultdict(list); by_dh=collections.defaultdict(list)
for r in recs:
    by_md5[r['md5']].append((r['split'],r['fn'])); by_dh[r['dhash']].append((r['split'],r['fn']))
g=[v for v in by_md5.values() if len(v)>1]; print('md5 dup groups',len(g))
g=[v for v in by_dh.values() if len(v)>1]
xs=[v for v in g if len(set(s for s,_ in v))>1]
print('dhash dup groups',len(g),'imgs',sum(len(v) for v in g),'| groups spanning splits',len(xs))
for v in xs[:8]: print('    ',v)
lab={(r['split'],r['fn']):r for r in recs}
inc=[]
for v in by_dh.values():
    if len(v)>1:
        cs=[collections.Counter(b[0] for b in lab[k]['boxes']) for k in v]
        if any(c!=cs[0] for c in cs): inc.append((v,[dict(c) for c in cs]))
print('dup images with DIFFERENT labels',len(inc))
for x in inc[:6]: print('    ',x)
