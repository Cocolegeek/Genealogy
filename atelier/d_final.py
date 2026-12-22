# 4) derniere uniformisation du papier, ombre du ciel, marges, encres, export
import cv2,numpy as np,json,sys
from b_lumiere import paper,tps,U,R
r=np.load('t/refl.npy');H,W=r.shape[:2];S=5
HC=6846   # la feuille s'arrete la : en dessous c'est la table
r=r[:HC].astype(np.float32);r/=50000;H=HC;bx=np.array([0,0]);Q=40;gs=(H//Q+1,W//Q+1)
q=(np.clip(r,0,1.27)*200).astype(np.uint8);e=np.full((H,W),255,np.uint8)
P,V=paper(q,e,bx);V=V/200.
# ombre de prise de vue au centre du ciel (mesuree par l'audit : neutre, max 15 %) : points d'ancrage virtuels
f0=tps(P,V,bx,gs,.0004,Q)
for x,y,g in((3060,2580,.936),(2740,2560,.97),(3400,2560,.97),(3060,2800,.962),(3060,2400,.975),(2460,2560,1.),(3620,2560,1.),(5800,2900,.978)):
    X,Y=x*5/3,y*5/3;P=np.r_[P,[[Y,X]]];V=np.r_[V,[f0[int(Y//Q),int(X//Q)]*g]]
wf=tps(P,V,bx,gs,.0004,Q)
for y in range(0,H,800):
    y1=min(H,y+800);mx,my=np.meshgrid(((np.arange(W)+.5)/Q-.5).astype(np.float32),((np.arange(y,y1)+.5)/Q-.5).astype(np.float32));r[y:y1]/=cv2.remap(wf,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
# marges : retire seulement les ombres larges, garde le grain et les encres
x0,x1,y0,y1=46*S-14,(46+2003)*S+14,88*S-14,(88+1198)*S+14
mg=np.ones((H,W),np.uint8);mg[y0:y1,x0:x1]=0;far=np.ones((H,W),np.uint8);far[y0-34:y1+34,x0-34:x1+34]=0
G=cv2.GaussianBlur(r[...,1],(0,0),3);loc=cv2.blur(r[...,1],(151,151));ink=cv2.dilate(((G<loc-.05)|(G<.75)).astype(np.uint8),np.ones((15,15),np.uint8))
m=(far*(1-ink)).astype(np.float32);qq=10;sz=(W//qq,H//qq);a=cv2.resize(r*m[...,None],sz,interpolation=cv2.INTER_AREA);k=cv2.resize(m,sz,interpolation=cv2.INTER_AREA);del G,loc,m
lo=0;d=0
for s,w in((7,1.),(20,.02),(60,.0005)):lo=lo+cv2.GaussianBlur(a,(0,0),s)*w;d=d+cv2.GaussianBlur(k,(0,0),s)*w
lo=cv2.resize(lo/(d[...,None]+1e-9),(W,H));mf=cv2.GaussianBlur(mg.astype(np.float32),(0,0),2)*mg
r/=(1+(lo-1)*mf[...,None]);del lo
pap=((np.array([216,232,240])/255+.055)/1.055)**2.4
r*=r;r*=pap.astype(np.float32);np.clip(r,0,1,out=r)
im=np.empty((H,W,3),np.uint8)
for y in range(0,H,800):
    t=r[y:y+800];im[y:y+800]=np.where(t<=.0031308,12.92*t,1.055*t**(1/2.4)-.055)*255+.5
del r
lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB);l,A,B=cv2.split(lab)
am,bm=[cv2.GaussianBlur(z,(0,0),9) for z in(A,B)];mm=(mg>0)&(ink==0);A2,B2=cv2.bilateralFilter(A,5,4,2),cv2.bilateralFilter(B,5,4,2);A2[mm]=am[mm];B2[mm]=bm[mm]
pres=np.zeros((H,W),np.uint8);pres[y0-110:y1+110,x0-110:x1+110]=1;pres&=mg   # papier au ras du cadre : teinte du papier voisin
g_=cv2.GaussianBlur(l,(0,0),2);pm=(pres>0)&(g_>205);loin=mm&(pres==0);ma,mb=np.median(A[loin][::50]),np.median(B[loin][::50]);A2[pm]=ma;B2[pm]=mb
src=cv2.imread('t/lab.png',0)[:H];amt=cv2.GaussianBlur((src>=sum(o['mag']<2.6 for o in json.load(open('t/info.json')))).astype(np.float32),(0,0),25)*.45
lf=l.astype(np.float32);sd=np.sqrt(np.maximum(cv2.blur(lf*lf,(15,15))-cv2.blur(lf,(15,15))**2,0));amt*=np.clip((sd-3)/4,0,1);del lf,sd
bl=cv2.GaussianBlur(l,(0,0),2.4);mxl=cv2.dilate(bl,np.ones((9,9),np.uint8))
o=l.astype(np.float32);o+=amt*(o-bl);o=np.minimum(o,np.maximum(mxl.astype(np.float32)+2,l));l=np.clip(o+.5,0,255).astype(np.uint8)
im=cv2.cvtColor(cv2.merge([l,A2,B2]),cv2.COLOR_LAB2BGR);im=im[:,30:].copy();W-=30
cv2.imwrite('final.png',im,[cv2.IMWRITE_PNG_COMPRESSION,2])
cv2.imwrite('v.jpg',cv2.resize(im,(2094,round(2094*H/W)),interpolation=cv2.INTER_AREA),[1,92]);print(W,H)
