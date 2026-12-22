# 2) ramene chaque photo a la meme lumiere : papier uniforme, voile de reflet retire, noir commun, aucun ecretage
import cv2,numpy as np,json,sys
from scipy.interpolate import RBFInterpolator
exec(open('ref/cartouches.py').read())   # liste R
U=5/3/.33
lin=np.array([((v/255+.055)/1.055)**2.4 if v>10 else v/255/12.92 for v in range(256)],np.float32)
B0=np.float32([.030,.021,.017])   # noir de reference (B,V,R) mesure par l'audit sur les zones sans voile
Hf,Wf=np.load('t/s00_a.npy',mmap_mode='r').shape[:2]
q=10
# masque sombre sur grille 1/5
dk5=(cv2.imread('ref/noir.png',0)>127).astype(np.uint8)
def tps(P,V,box,gs,sm,q):
    ys=(np.arange(gs[0])+.5)*q+box[0];xs=(np.arange(gs[1])+.5)*q+box[1];gy,gx=np.meshgrid(ys,xs,indexing='ij')
    f=RBFInterpolator(P/1700.,V,kernel='thin_plate_spline',smoothing=sm,degree=1);Z=np.c_[gy.ravel(),gx.ravel()]/1700.
    z=np.concatenate([f(Z[i:i+20000]) for i in range(0,len(Z),20000)]).reshape(gs[0],gs[1],-1).astype(np.float32)
    return np.clip(z,V.min(0),V.max(0))
def paper(a,e,box):
    P=[];V=[]
    for r in R:
        x0,y0,x1,y1=[int(round(v*U)) for v in(r[0]+5,r[1]+3,r[2]-5,r[3]-3)];x0-=box[1];x1-=box[1];y0-=box[0];y1-=box[0]
        if x0<0 or y0<0 or x1>a.shape[1] or y1>a.shape[0] or e[y0:y1,x0:x1].min()<20:continue
        p=a[y0:y1:3,x0:x1:3].reshape(-1,3);s=p.sum(1);t=np.percentile(s,[50,85]);p=p[(s>=t[0])&(s<=t[1])]
        P.append(((y0+y1)/2+box[0],(x0+x1)/2+box[1]));V.append(p.mean(0))
    return np.array(P),np.array(V)
def up(z,sh):return cv2.resize(z,(sh[1],sh[0]),interpolation=cv2.INTER_LINEAR)
def lineaire(v):v=np.asarray(v,float)/255;return np.where(v>.04045,((v+.055)/1.055)**2.4,v/12.92)
if __name__=='__main__':
    info=json.load(open('t/info.json'));Q=40
    for k,o in enumerate(info):
        a=np.load(f't/s{k:02d}_a.npy');e=np.load(f't/s{k:02d}_e.npy');box=np.array(o['box']);h,w=a.shape[:2];gs=(h//Q+1,w//Q+1)
        P,V=paper(a,e,box);wf=np.exp(tps(P,np.log(lineaire(V)),box,gs,.01,Q))
        # voile : percentile bas des zones reellement noires, par case de 160 px, puis moyenne ponderee
        c=5;a5=cv2.resize(a,(w//c,h//c),interpolation=cv2.INTER_AREA);l5=cv2.LUT(a5,lin)/up(wf,(h//c,w//c));m5=dk5[box[0]//c:box[0]//c+h//c,box[1]//c:box[1]//c+w//c]
        m5=m5[:h//c,:w//c];l5=l5[:m5.shape[0],:m5.shape[1]];e5=e[::c,::c][:m5.shape[0],:m5.shape[1]]
        n=32 if o['mag']>=2.6 else 20;gh,gw=m5.shape[0]//n+1,m5.shape[1]//n+1;num=np.zeros((gh,gw,3),np.float32);wt=np.zeros((gh,gw),np.float32)
        for y in range(gh):
            for x in range(gw):
                s=np.s_[y*n:(y+1)*n,x*n:(x+1)*n];m=(m5[s]>0)&(e5[s]>8)
                if m.sum()<n*1.6:continue
                t=np.percentile(l5[s][m],8,axis=0);ww=np.sqrt(m.sum());num[y,x]=np.maximum(t,B0*.6)*ww;wt[y,x]=ww
        v=np.zeros_like(num);cw=np.zeros_like(wt)
        for s_,f_ in((1.3,1.),(3.,.05),(9.,.002)):
            d=cv2.GaussianBlur(wt,(0,0),s_)*f_;v+=cv2.GaussianBlur(num,(0,0),s_)*f_;cw+=d
        v/=cw[...,None]
        # agrandissement au pas du bloc (160 px)
        vq=cv2.resize(v,(round(gw*n/8),round(gh*n/8)),interpolation=cv2.INTER_CUBIC)[:gs[0],:gs[1]]
        if vq.shape[:2]!=gs:vq=cv2.copyMakeBorder(vq,0,max(0,gs[0]-vq.shape[0]),0,max(0,gs[1]-vq.shape[1]),cv2.BORDER_REPLICATE)
        out=np.zeros(a.shape,np.uint16);st=800
        WF=wf;tm=np.float32
        for y in range(0,h,st):
            y1=min(h,y+st);yy=((np.arange(y,y1)+.5)/Q-.5).astype(np.float32);xx=((np.arange(w)+.5)/Q-.5).astype(np.float32)
            mx,my=np.meshgrid(xx,yy);W_=cv2.remap(wf,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);V_=cv2.remap(vq,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            z=cv2.LUT(a[y:y1],lin);z/=W_;z=(z-V_+B0)/(1-V_+B0)
            t=np.float32(B0*.9);lo=z<t;z=np.where(lo,t*np.exp(np.clip(z/t-1,-3,0)),z)
            out[y:y1]=np.sqrt(np.clip(z,0,1.65))*50000
        np.save(f't/n{k:02d}.npy',out);np.save(f't/v{k:02d}.npy',vq)
        print(k,o['f'],'papier',len(P),'voile med/max V',np.median(v[...,1]).round(3),v[...,1].max().round(3),flush=True)
