# 1) redresse la vue de reference et recale chaque photo dessus (toute photo ajoutee dans orig/ est prise en compte)
import cv2,numpy as np,glob,os,json
S=5;fw,fh=2003,1198;L,T,Rr,B=46,88,45,97
W,H=(L+fw+Rr)*S,(T+fh+B)*S
O='photos/';OLD='ref/'
rd=lambda f:cv2.imread(f,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
g8=lambda i:cv2.createCLAHE(3,(8,8)).apply(cv2.cvtColor(i,cv2.COLOR_BGR2GRAY))
sift=cv2.SIFT_create(14000,contrastThreshold=.02)
def feats(i,s):
    j=cv2.resize(i,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);k,d=sift.detectAndCompute(g8(j),None);return np.float32([p.pt for p in k])/s,d
def coords():
    # memes reperes de cadre que la 1re version (mesures sur r1.png)
    R=np.load(OLD+'R.npy');r1=cv2.imread(OLD+'r1.png');g=cv2.GaussianBlur(cv2.cvtColor(r1,cv2.COLOR_BGR2GRAY),(0,0),1).astype(float);ml,mt=90,100
    def first(l):
        d=np.where(l<np.median(l[:8])-40)[0];return d[0] if len(d) else np.nan
    xs=np.arange(20,fw-20,12);ys=np.arange(20,fh-20,12)
    top=np.array([first(np.median(g[mt-14:mt+20,ml+x-4:ml+x+5],1))-14 for x in xs]);bot=np.array([14-first(np.median(g[mt+fh-20:mt+fh+14,ml+x-4:ml+x+5],1)[::-1]) for x in xs])
    lef=np.array([first(np.median(g[mt+y-4:mt+y+5,ml-14:ml+20],0))-14 for y in ys]);rig=np.array([14-first(np.median(g[mt+y-4:mt+y+5,ml+fw-20:ml+fw+14],0)[::-1]) for y in ys])
    def fit(t,v,deg,n):
        m=np.isfinite(v)
        for _ in range(6):
            p=np.polyfit(t[m]/n,v[m],deg);e=np.abs(np.polyval(p,t/n)-v);m=np.isfinite(v)&(e<max(1.2,2*np.nanmedian(e)))
        return p
    pt,pb,pl,pr=fit(xs,top,5,fw),fit(xs,bot,5,fw),fit(ys,lef,3,fh),fit(ys,rig,3,fh)
    # la 1re version echantillonnait (i+.5)/3-L : on garde exactement le meme repere
    X,Y=np.meshgrid((np.arange(W//2,dtype=np.float32)*2+1)/S-L,(np.arange(H//2,dtype=np.float32)*2+1)/S-T)
    u=np.clip(X[0]/fw,0,1);v=np.clip(Y[:,0]/fh,0,1)
    X+=(ml+np.outer(np.polyval(pl,v),1-u)+np.outer(np.polyval(pr,v),u)).astype(np.float32)
    Y+=(mt+np.outer(1-v,np.polyval(pt,u))+np.outer(v,np.polyval(pb,u))).astype(np.float32)
    return hom(np.linalg.inv(R),X,Y)
def hom(M,X,Y):
    M=(M/M[2,2]).astype(np.float32);w=M[2,0]*X+M[2,1]*Y+M[2,2]
    return (M[0,0]*X+M[0,1]*Y+M[0,2])/w,(M[1,0]*X+M[1,1]*Y+M[1,2])/w
if __name__=='__main__':
    files=sorted(glob.glob(O+'*.jpg'));ov=cv2.imread(OLD+'ov.png');po,do=feats(ov,2) if False else (None,None)
    # la reference = la photo qui montre le plus de surface
    ks,ds=sift.detectAndCompute(g8(cv2.resize(ov,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)),None);po=np.float32([p.pt for p in ks])/2
    info=[]
    for f in files:
        i=rd(f);p,d=feats(i,.6);m=[a for a,b in cv2.BFMatcher().knnMatch(d,ds,k=2) if a.distance<.75*b.distance]
        P=np.float32([p[a.queryIdx] for a in m]);Q=np.float32([po[a.trainIdx] for a in m])
        M,ok=cv2.findHomography(P,Q,cv2.USAC_MAGSAC,3,maxIters=20000);n=int(ok.sum());h,w=i.shape[:2]
        c=cv2.perspectiveTransform(np.float32([[[0,0],[w,0],[w,h],[0,h]]]),M)[0];mag=float((w*h/cv2.contourArea(c))**.5)
        info.append(dict(f=os.path.basename(f),n=n,mag=mag,M=M.tolist()));print(info[-1]['f'],n,'def.',round(mag,2),flush=True)
    info=[i for i in info if i['n']>60];info.sort(key=lambda i:i['mag'])
    OX,OY=coords()
    def full(img,mx,my,interp,bm):
        # remap pleine definition par bandes a partir de cartes en demi-definition
        h2,w2=mx.shape;out=np.zeros((h2*2,w2*2,3),np.uint8);st=300
        for y in range(0,h2,st):
            a,b=max(0,y-2),min(h2,y+st+2);u=[cv2.resize(m[a:b],(w2*2,(b-a)*2),interpolation=cv2.INTER_LINEAR)[(y-a)*2:(y-a)*2+2*(min(h2,y+st)-y)] for m in(mx,my)]
            out[y*2:y*2+u[0].shape[0]]=cv2.remap(img,u[0],u[1],interp,borderMode=bm)
        return out
    b0=rd(O+info[0]['f']);mx,my=hom(np.linalg.inv(np.array(info[0]['M'])),OX,OY)
    base=full(b0,mx,my,cv2.INTER_LANCZOS4,cv2.BORDER_REPLICATE);H,W=base.shape[:2]
    cv2.imwrite('t/base.png',base)
    for f in glob.glob('t/s*'):os.remove(f)
    np.save('t/s00_a.npy',base);np.save('t/s00_e.npy',np.full((H,W),255,np.uint8));info[0]['box']=[0,0]
    ref=cv2.resize(base,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);del base,b0
    for k,o in enumerate(info[1:],1):
        s=rd(O+o['f']);h,w=s.shape[:2];mx,my=hom(np.linalg.inv(np.array(o['M'])),OX,OY)
        ok=(mx>6)&(mx<w-7)&(my>6)&(my<h-7);yy=np.where(ok.any(1))[0];xx=np.where(ok.any(0))[0];sl=np.s_[yy[0]:yy[-1]+1,xx[0]:xx[-1]+1]
        mx,my,ok=mx[sl].copy(),my[sl].copy(),ok[sl].copy();b=ref[sl];sb=cv2.GaussianBlur(s,(0,0),max(.3,o['mag']/S*.8))
        for it,(sm,lim) in enumerate(((46,14),(30,8),(18,5))):
            a=cv2.remap(sb,mx,my,cv2.INTER_LINEAR);a[~ok]=b[~ok]
            ga,gb=[cv2.GaussianBlur(g8(z),(0,0),1.6) for z in(a,b)];d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setPatchSize(16);d.setPatchStride(6);fl=d.calc(gb,ga,None)
            gx=cv2.Sobel(gb,cv2.CV_32F,1,0);gy=cv2.Sobel(gb,cv2.CV_32F,0,1);we=cv2.GaussianBlur(np.minimum(gx*gx+gy*gy,2e4),(0,0),5);del gx,gy
            we*=ok.astype(np.uint8)*(np.abs(fl).max(2)<lim);we+=1e-3
            den=cv2.GaussianBlur(we,(0,0),sm);D=[cv2.GaussianBlur(fl[...,c]*we,(0,0),sm)/den for c in(0,1)]
            r=np.hypot(*D)[ok]*2;yg,xg=np.mgrid[0:mx.shape[0],0:mx.shape[1]].astype(np.float32);xg+=D[0];yg+=D[1];del fl,we,den
            mx,my=[cv2.remap(m,xg,yg,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for m in(mx,my)];del xg,yg
            print(k,o['f'],round(o['mag'],2),'passe',it,'decalage',r.mean().round(2),np.percentile(r,99).round(2),flush=True)
        ok=(mx>6)&(mx<w-7)&(my>6)&(my<h-7)
        e=np.where(ok,np.clip(np.minimum(np.minimum(mx,w-1-mx),np.minimum(my,h-1-my))*S/o['mag'],0,255),0).astype(np.uint8)
        src=s if o['mag']<S*1.15 else cv2.GaussianBlur(s,(0,0),.35*o['mag']/S)
        a=full(src,mx,my,cv2.INTER_LANCZOS4,cv2.BORDER_REFLECT)
        np.save(f't/s{k:02d}_a.npy',a);np.save(f't/s{k:02d}_e.npy',cv2.resize(e,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_NEAREST));o['box']=[int(yy[0])*2,int(xx[0])*2]
        a=cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
        m1=cv2.GaussianBlur((e>40).astype(np.float32),(0,0),4)[...,None];q=5;sz=(a.shape[1]//q,a.shape[0]//q)
        lo=lambda z:cv2.resize(cv2.GaussianBlur(cv2.resize(z,sz,interpolation=cv2.INTER_AREA).astype(np.float32),(0,0),10),(a.shape[1],a.shape[0]))+4
        ref[sl]=np.clip(b*(1-m1)+np.clip(a*(lo(b)/lo(a)),0,255)*m1,0,255).astype(np.uint8);del a,m1
    cv2.imwrite('t/ref.png',ref);json.dump(info,open('t/info.json','w'))
    print(W,H)
