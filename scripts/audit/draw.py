"""Draw label boxes (green=class 0, red=class 1) on images into one contact sheet.
Usage: python draw.py <dataset_root> <out.jpg> <id_prefix> [<id_prefix> ...]"""
import sys,glob
from PIL import Image,ImageDraw
R=sys.argv[1]; out=sys.argv[2]; stems=sys.argv[3:]
tiles=[]
for st in stems:
    ip=glob.glob(f'{R}/*/images/{st}*')[0]; lp=ip.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
    im=Image.open(ip).convert('RGB'); W,H=im.size; d=ImageDraw.Draw(im)
    for l in open(lp):
        c,x,y,w,h=map(float,l.split())
        d.rectangle([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H],outline=(0,255,0) if c==0 else (255,0,0),width=max(2,W//300))
    im.thumbnail((640,640)); d=ImageDraw.Draw(im); d.rectangle([0,0,640,22],fill=(0,0,0)); d.text((4,4),ip.split('/')[-3]+'/'+st,fill=(255,255,0))
    tiles.append(im)
cols=3; rows=(len(tiles)+cols-1)//cols
S=Image.new('RGB',(640*cols,640*rows),(40,40,40))
for i,t in enumerate(tiles): S.paste(t,((i%cols)*640,(i//cols)*640))
S.save(out)
