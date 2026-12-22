# 2 bis) photos prises sous une autre lumiere : teintes ramenees a celles du jour, d'apres les zones communes. Mesure aussi la nettete reelle.
import cv2,numpy as np,json,collections
info=json.load(open('t/info.json'));K=len(info);C=np.float32([.2,.5,.3])
N=[np.load(f't/n{k:02d}.npy',mmap_mode='r+') for k in range(K)];E=[np.load(f't/s{k:02d}_e.npy',mmap_mode='r') for k in range(K)]
# une seance = photos prises a moins d'une heure de la vue de reference (heure lue dans le nom du fichier)
from datetime import datetime as dt
import re
h=lambda f:dt.strptime(''.join(re.search(r'(\d{8})_(\d{6})',f).groups()),'%Y%m%d%H%M%S')
for o in info:o['soir']=abs((h(o['f'])-h(info[0]['f'])).total_seconds())>3600
print('autre lumiere :',[o['f'][-10:-4] for o in info if o['soir']])
def cut(k,x,y,s):
    by,bx=info[k]['box'];n=N[k]
    if y<by or x<bx or y+s>by+n.shape[0] or x+s>bx+n.shape[1] or E[k][y-by:y-by+s,x-bx:x-bx+s].min()<40:return None
    return np.array(n[y-by:y-by+s,x-bx:x-bx+s]).astype(np.float32)/50000
V=[float(np.median(np.load(f't/v{k:02d}.npy')[...,1])) for k in range(K)]
jour=[k for k,o in enumerate(info) if not o['soir'] and o['mag']>2.6];acc=collections.defaultdict(list);X=[];Y=[];W=[]
for y in range(450,6250,300):
    for x in range(260,10150,300):
        v={k:cut(k,x,y,300) for k in range(1,K)};v={k:p for k,p in v.items() if p is not None}
        J=[k for k in v if k in jour]
        if not J:continue
        t=np.mean([cv2.resize(cv2.GaussianBlur(v[k],(0,0),4),(50,50),interpolation=cv2.INTER_AREA) for k in J],0).reshape(-1,3)
        for k in v:
            if info[k]['soir']:
                s=cv2.resize(cv2.GaussianBlur(v[k],(0,0),4),(50,50),interpolation=cv2.INTER_AREA).reshape(-1,3);c=(s.max(1)-s.min(1));m=np.abs(s@C-t@C)<.12
                X.append(1-s[m]);Y.append(1-t[m]);W.append(np.minimum(c[m],.3)+.01)
X,Y,W=np.concatenate(X),np.concatenate(Y),np.concatenate(W);A=np.eye(3);w=W.copy()
for _ in range(6):
    R_=(X*w[:,None]).T@X;A=np.linalg.solve(R_+np.eye(3)*w.sum()*1e-4,(X*w[:,None]).T@Y+np.eye(3)*w.sum()*1e-4);r=np.linalg.norm(Y-X@A,axis=1);w=W/(1+(r/.04)**2)
ch=lambda z:np.c_[z[:,0]-z@C,z[:,2]-z@C];b=(X[:,2]-X[:,0]>.08);print('matrice soir->jour\n',A.T.round(3));rr=(X[:,0]-X[:,2]>.08)
for n_,m in(('bleus',b),('rouges',rr)):print(n_,m.sum(),'jour',(-ch(Y[m]).mean(0)).round(3),'soir avant',(-ch(X[m]).mean(0)).round(3),'apres',(-ch((X@A)[m]).mean(0)).round(3))
A=A.astype(np.float32)
for k,o in enumerate(info):
    if o['soir'] and not o.get('teinte'):
        for y in range(0,N[k].shape[0],500):
            z=1-N[k][y:y+500].astype(np.float32)/50000;N[k][y:y+500]=(np.clip(1-z@A,.03,1.284)*50000).astype(np.uint16)
        o['teinte']=True;N[k].flush()
# nettete locale : detail fin (bruit retire) de chaque photo compare a la meilleure photo de la meme zone, cases de 100 px
q=100;H=max(o['box'][0]+n.shape[0] for o,n in zip(info,N));W_=max(o['box'][1]+n.shape[1] for o,n in zip(info,N));gh,gw=H//q+1,W_//q+1;S=np.full((K,gh,gw),np.nan,np.float32)
for k,o in enumerate(info):
    by,bx=o['box'];n=N[k]
    for y in range(by//q+1,(by+n.shape[0])//q):
        for y_ in [y*q-by]:
            y0,y1=max(0,y_-8),min(n.shape[0],y_+q+8);p=(np.array(n[y0:y1]).astype(np.float32)/50000)@C;hf=cv2.GaussianBlur(p,(0,0),.8)-cv2.GaussianBlur(p,(0,0),2.2);hf=hf[y_-y0:y_-y0+q]
            for x in range(bx//q+1,(bx+n.shape[1])//q):
                c=hf[:,x*q-bx:x*q-bx+q]
                if E[k][min(y_+50,n.shape[0]-1),x*q-bx+50]<6:continue
                v2=c*c;b=np.percentile(cv2.blur(v2,(17,17))[4::8,4::8],12);S[k,y,x]=np.sqrt(max(v2.mean()-b,1e-8))
val=np.isfinite(S);best=np.nanmax(np.where(val[2:],S[2:],0),0);wg=np.minimum(best,.06)**2+1e-7   # les zones pleines de traits comptent plus
for k,o in enumerate(info):
    m=val[k].astype(np.float32)*wg.astype(np.float32);r=np.where(val[k],S[k],0)/np.maximum(best,1e-4);r=np.clip(r,0,1.3).astype(np.float32)
    L=cv2.GaussianBlur(r*m,(0,0),2.2)/(cv2.GaussianBlur(m,(0,0),2.2)+1e-9);L=np.where(cv2.GaussianBlur(val[k].astype(np.float32),(0,0),2.2)>.02,L,.8);np.save(f't/q{k:02d}.npy',L.astype(np.float32));o['net']=float(np.median(L[val[k]]))
json.dump(info,open('t/info.json','w'));print('nettete',[(o['f'][-10:-4],round(o['net'],2)) for o in info])
