# 3) fusion multi-bandes : detail de la photo la plus nette et la moins voilee, couleur de la moins voilee, teintes larges moyennees
import cv2,numpy as np,json,gc
from b_lumiere import R,U
info=json.load(open('t/info.json'));H,W=np.load('t/s00_a.npy',mmap_mode='r').shape[:2];q=10;H=H//q*q;W=W//q*q;hs,ws=H//q,W//q
C=np.float32([.2,.5,.3]);G=cv2.GaussianBlur;PAD=200
ss=lambda t:(lambda u:u*u*(3-2*u))(np.clip(t,0,1));st=lambda z,a,b:np.clip((z-a)/(b-a),0,1)
def up(z,sh):return cv2.resize(z,(sh[1],sh[0]),interpolation=cv2.INTER_LINEAR)
def masque(d,s):   # cartouches, bords adoucis
    M=np.zeros((H,W),np.uint8)
    for r in R:
        x0,y0,x1,y1=[int(round(z*U)) for z in(r[0]+3,r[1]+2,r[2]+6,r[3]-1)];M[max(0,y0-d):max(0,y1+d),max(0,x0-d):max(0,x1+d)]=255
    return cv2.GaussianBlur(M,(0,0),s)
num=np.zeros((hs,ws,3),np.float32);den=np.zeros((hs,ws),np.float32)
best=np.full((H,W),1e-4,np.float32);best2=np.full((hs,ws),1e-4,np.float32);cb=np.zeros((H,W,2),np.float32);cw=np.zeros((H,W),np.float32);lab=np.zeros((H,W),np.uint8)
BOOST=json.load(open('boost.json'));N0=np.load('t/n00.npy',mmap_mode='r');MC=masque(-6,5)
for k,o in enumerate(info):
    N=np.load(f't/n{k:02d}.npy',mmap_mode='r');E=np.load(f't/s{k:02d}_e.npy',mmap_mode='r');by,bx=o['box'];p=PAD if k else 0
    Y0,X0=max(0,(by-p)//q*q),max(0,(bx-p)//q*q);Y1,X1=min(H,-(-(by+N.shape[0]+p)//q)*q),min(W,-(-(bx+N.shape[1]+p)//q)*q);h,w=Y1-Y0,X1-X0
    n=np.zeros((h,w,3),np.float32);e=np.zeros((h,w),np.uint8);ye,xe=min(H,by+N.shape[0]),min(W,bx+N.shape[1]);s_=np.s_[by-Y0:ye-Y0,bx-X0:xe-X0]
    n[s_]=N[:ye-by,:xe-bx];n/=50000;e[s_]=E[:ye-by,:xe-bx]
    if 'IMG_20261222_111408' in o['f']:e[max(0,6836-Y0):]=0   # ombre du bord de feuille sur cette photo
    ok=(e>6);n*=ok[...,None];sl=np.s_[Y0:Y1,X0:X1];sq=np.s_[Y0//q:Y1//q,X0//q:X1//q];sz=(w//q,h//q)
    V=np.load(f't/v{k:02d}.npy')[...,1];gy,gx=np.meshgrid((np.arange(h//q)*q+q/2+Y0-by)/40-.5,(np.arange(w//q)*q+q/2+X0-bx)/40-.5,indexing='ij')
    vq=np.clip(cv2.remap(V,gx.astype(np.float32),gy.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE),0,.4)
    a=cv2.resize(n,sz,interpolation=cv2.INTER_AREA)
    if k==0:b_q=a.copy()
    else:
        mk=cv2.resize(ok.astype(np.float32),sz,interpolation=cv2.INTER_AREA);d=G(mk,(0,0),26)[...,None]+1e-4
        g=np.clip((G(b_q[sq]*mk[...,None],(0,0),26)/d+.08)/(G(a,(0,0),26)/d+.08),.8,1.25);n*=up(g,(h,w))
        for y in range(0,h,600):   # hors photo : vue large, pour que les moyennes ne butent pas sur un bord
            z=n[y:y+600];mm=~ok[y:y+600];z[mm]=N0[Y0+y:Y0+y+z.shape[0],X0:X1][mm].astype(np.float32)/50000
        a=cv2.resize(n,sz,interpolation=cv2.INTER_AREA)
    lw=G(a,(0,0),6);eq=cv2.resize(e,sz,interpolation=cv2.INTER_AREA).astype(np.float32);t=ss((eq-6)/245)
    wl=(np.full_like(t,.35) if k==0 else t*(.2 if o.get('soir') else 1.))*np.exp(-7*vq);num[sq]+=lw*wl[...,None];den[sq]+=wl
    n-=up(lw,(h,w));y=n@C;d2=np.dstack([n[...,0]-y,n[...,2]-y]);del n;gc.collect()
    ql=min(o['mag'],5.)/5;net=np.load(f't/q{k:02d}.npy');gy,gx=np.meshgrid((np.arange(h//q)*q+q/2+Y0)/100-.5,(np.arange(w//q)*q+q/2+X0)/100-.5,indexing='ij');net=cv2.remap(net,gx.astype(np.float32),gy.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    Q=ql**.5*net**2.5*np.exp(-6*vq);lum=.6 if o.get('soir') else 1.   # la couleur vient d'abord des photos de jour
    for r in BOOST:
        if r['f']==o['f']:
            x0,y0,ww,hh=[int(z*5/3) for z in r['r']];mm=np.zeros((h,w),np.uint8);mm[max(0,y0-Y0):max(0,y0+hh-Y0),max(0,x0-X0):max(0,x0+ww-X0)]=1
            Q=Q*(1+(r['g']-1)*cv2.resize(mm,sz,interpolation=cv2.INTER_AREA))
    large=o['mag']<2.6
    if large:   # la vue large ternit les encres : gain de couleur mesure sur les traits communs avec les gros plans
        rr,bb,yy=G(d2[...,1],(0,0),3),G(d2[...,0],(0,0),3),G(y,(0,0),3)
        g=(1+.6*st(rr,.015,.05)+.85*st(bb,.01,.035))*(1-.8*st(-yy,.2,.35));g=np.minimum(g,np.maximum(.4,.10/np.maximum(np.maximum(rr,bb),.02)))-1;del rr,bb,yy
        g*=(MC[sl]/255.).astype(np.float32);g*=up(1-st(lw[...,0]-lw[...,2],.02,.06),(h,w));d2*=(1+g)[...,None];del g
    ef=e.astype(np.float32);wc=((np.exp(-14*up(vq,(h,w)))*np.clip((ef-6)/60,0,1)*(ql**2*.15 if large else ql**2*lum)+(.05 if k==0 else 0))**3).astype(np.float32)
    al=wc/(wc+cw[sl]+1e-12)
    if k:al*=ss((ef-6)/120)
    cb[sl]*=(1-al)[...,None];cb[sl]+=d2*al[...,None];cw[sl]+=wc;del d2,wc,al;gc.collect()
    ym=G(y,(0,0),12);y-=ym
    if k==0:hy=y;hm=ym;continue
    wt=np.where(ok,np.clip((ef-4)/34,.05,1)*up(Q.astype(np.float32),(h,w)),0).astype(np.float32)
    if large:wt*=np.where(e>40,1,.01)
    # nuances larges : priorite aux photos de jour (l'ombre du telephone marque celles du soir)
    w2=cv2.resize(wt,sz,interpolation=cv2.INTER_AREA)*(.3 if o.get('soir') or o['mag']<2.6 else 1.);b2=best2[sq];win2=w2>b2;b2[win2]=w2[win2]
    bs=best[sl];win=wt>bs;win=(cv2.medianBlur(win.astype(np.uint8),5)>0)&ok;bs[win]=wt[win];lab[sl][win]=k;del wt
    al=G(win.astype(np.float32),(0,0),7)*ss((ef-6)/70);hy[sl]=hy[sl]*(1-al)+y*al
    al=cv2.resize(G(win2.astype(np.float32),(0,0),3.5),(w,h))*ss((ef-6)/110);hm[sl]=hm[sl]*(1-al)+ym*al
    del al,win,y,ym,ef,e;gc.collect();print(k,flush=True)
hy+=hm;del hm;num/=den[...,None]+1e-9;cv2.imwrite('t/lab.png',lab);del best,den,cw,MC;gc.collect()
L=cv2.resize(num,(W,H),interpolation=cv2.INTER_CUBIC)
L[...,0]+=hy;L[...,0]+=cb[...,0];L[...,2]+=hy;L[...,2]+=cb[...,1];L[...,1]+=hy;L[...,1]-=(C[0]*cb[...,0]+C[2]*cb[...,1])/C[1];del hy,cb;gc.collect()
# reflets sur l'encre : meme gain sur les trois couleurs, seulement sur un trait deja present, jamais sur le tronc ni les feuilles
M=masque(34,6);out=np.empty((H,W,3),np.uint16);tot=0;B=100
for y in range(0,H,1000):
    a,b=max(0,y-B),min(H,y+1000+B);p=L[a:b];Y=p@C;yb=(N0[a:b,:W].astype(np.float32)/50000)@C
    tr=np.clip((.5-cv2.blur((G(yb,(0,0),1)<.45).astype(np.float32),(61,61)))/.12,0,1);Yl=G(Y,(0,0),2.5)
    g=np.clip((yb+.03)/(Yl+.03),.45,1);wm=((yb<.52)&(Yl<.75)).astype(np.float32);g=G(g*wm+(1-wm),(0,0),3);g=(1-g)*np.clip((.80-Y)/.25,0,1)*(M[a:b]/255.)*tr
    tot+=int((g>.03).sum());r=np.clip(p*(1-g)[...,None],.05,1.29)*50000;out[y:min(H,y+1000)]=r[y-a:y-a+min(1000,H-y)]
print('pixels d encre repris',tot);np.save('t/refl.npy',out)
