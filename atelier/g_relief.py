# relief pour la vue 3D : cartouches > cadre > arbre et figures > ciel, tire des formes peintes elles-memes
import cv2,numpy as np
from b_lumiere import R,U
im=cv2.imread('final.png');H,W=im.shape[:2];w=2048;s=w/W;h=round(H*s)
cv2.imwrite('site/3d-hd.jpg',cv2.resize(im,(8192,round(H*8192/W)),interpolation=cv2.INTER_AREA),[1,90]);cv2.imwrite('site/3d.jpg',cv2.resize(im,(4096,round(H*4096/W)),interpolation=cv2.INTER_AREA),[1,91])
m=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA);lab=cv2.cvtColor(m,cv2.COLOR_BGR2LAB).astype(int);L=lab[...,0];ch=np.hypot(lab[...,1]-128,lab[...,2]-128)
X=lambda v:int(round((v*U-30)*s));Y=lambda v:int(round(v*U*s))
fx0,fx1,fy0,fy1=round((230-30)*s),round((230+10015-30)*s),round(440*s),round((440+5990)*s);t=round(200*s)
cards=np.zeros((h,w),np.uint8);T=[(r[0],r[1],r[2],r[3]) for r in R if r[1]>100 and r[3]<1280 and r[0]>45 and r[2]<2030]
T+=[(460,130,622,150),(1470,130,1632,150),(520,290,592,325),(1508,292,1572,325),(478,517,602,556),(1470,520,1592,556),(444,783,650,808),(1448,783,1652,808)]
bad=0;F=5220;fs=F/W;big=cv2.resize(im,(F,round(H*fs)),interpolation=cv2.INTER_AREA);g=cv2.cvtColor(big,cv2.COLOR_BGR2LAB);gl=g[...,0].astype(int)
bk=(cv2.GaussianBlur(g[...,2],(0,0),2).astype(int)-128)
barr=((gl<cv2.blur(g[...,0],(41,41)).astype(int)-26)|(gl<176)|(bk<1)).astype(np.uint8);barr=cv2.morphologyEx(barr,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
XF=lambda v:int(round((v*U-30)*fs));YF=lambda v:int(round(v*U*fs));cb=np.zeros(gl.shape,np.uint8)
for x0,y0,x1,y1 in T:
    a,b,c,d=XF(x0+5),YF(y0+5),XF(x1-5),YF(y1-5);ar=(c-a)*(d-b);hh=y1-y0;ww=x1-x0
    A_,B_,C_,D_=max(0,XF(x0-ww*.25-8)),max(0,YF(y0-hh*1.3-8)),XF(x1+ww*.25+8),YF(y1+hh*1.3+12);z=barr[B_:D_,A_:C_].copy()
    y_,x_=np.where(z[b-B_:d-B_,a-A_:c-A_]==0);comp=np.zeros(z.shape,np.uint8)
    for i in np.linspace(0,len(y_)-1,9).astype(int) if len(y_) else []:
        p=(int(a-A_+x_[i]),int(b-B_+y_[i]))
        if comp[p[1],p[0]]:continue
        mk=np.zeros((z.shape[0]+2,z.shape[1]+2),np.uint8);cv2.floodFill(z.copy(),mk,p,2,flags=4|cv2.FLOODFILL_MASK_ONLY|(1<<8));q=mk[1:-1,1:-1]
        if not(q[0].any() or q[-1].any() or q[:,0].any() or q[:,-1].any()):comp|=q
    comp=cv2.morphologyEx(cv2.copyMakeBorder(comp,40,40,40,40,cv2.BORDER_CONSTANT),cv2.MORPH_CLOSE,np.ones((31,31),np.uint8))[40:-40,40:-40]
    if comp.sum()<ar*.6:comp[b-B_:d-B_,a-A_:c-A_]=1;bad+=1
    cb[B_:D_,A_:C_]|=comp
cb=cv2.dilate(cv2.morphologyEx(cb,cv2.MORPH_OPEN,np.ones((13,13),np.uint8)),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
cards=(cv2.resize(cb*255,(w,h),interpolation=cv2.INTER_AREA)>127).astype(np.uint8)
cards=cv2.morphologyEx(cards,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));n,lb,stt,_=cv2.connectedComponentsWithStats(1-cards)
for i in range(1,n):
    if stt[i,4]<120:cards[lb==i]=1
for a,b,c,d in((80,701,526,766),(540,701,993,766),(1051,703,1511,768),(1524,703,1960,768),(206,932,426,992),(661,931,880,992),(1163,932,1381,994),(1620,934,1842,996),(436,1083,656,1147),(1389,1086,1614,1147)):cards[b:d,a:c]=1
ins=np.zeros((h,w),np.uint8);ins[fy0+t:fy1-t+4,fx0+t:fx1-t]=1
hue=lab[...,2]-128;obj=((L<138)|((ch>30)&(hue>-8))|((lab[...,1]-128)>9)).astype(np.uint8)&ins
obj=cv2.morphologyEx(obj,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)));obj=cv2.morphologyEx(obj,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
n,lb,stt,_=cv2.connectedComponentsWithStats(obj);k=stt[:,4]>=90;k[0]=False;obj=k[lb].astype(np.uint8)
n,lb,stt,_=cv2.connectedComponentsWithStats(1-obj)
for i in range(1,n):
    if stt[i,4]<220:obj[lb==i]=1
plat=np.zeros((h,w),np.uint8)
for a,b,c,d in((456,790,622,904),(1436,790,1592,896)):   # ecussons 'Branche ...' : un seul plateau, texte compris
    z=cv2.copyMakeBorder((((ch[b:d,a:c]>13)&(hue[b:d,a:c]<9))|((lab[b:d,a:c,1]-128)>7)|(L[b:d,a:c]<150)).astype(np.uint8),30,30,30,30,cv2.BORDER_CONSTANT);z=cv2.morphologyEx(cv2.morphologyEx(z,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
    k_,lb_,st_,_=cv2.connectedComponentsWithStats(z);z=(lb_==1+np.argmax(st_[1:,4])).astype(np.uint8);z=cv2.fillConvexPoly(np.zeros_like(z),cv2.convexHull(cv2.findNonZero(z)),1);plat[b:d,a:c]|=cv2.morphologyEx(z,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))[30:-30,30:-30]
for a,b,c,d in((496,902,570,934),(1444,902,1522,934)):obj[b:d,a:c]=0   # 'le Pere', 'la Mere' : a plat
obj[plat>0]=0
Z=np.zeros((h,w),np.float32)
fr=np.zeros((h,w),np.uint8);fr[fy0:fy1,fx0:fx1]=1;fr[ins>0]=0;d=cv2.distanceTransform(fr,cv2.DIST_L2,5)/(t/2);prof=np.clip(.28+.42*np.sqrt(np.clip(1-(1-np.clip(d,0,1))**2,0,1)),0,1);Z=np.where(fr>0,prof,Z)
dd=cv2.distanceTransform(obj,cv2.DIST_L2,5);Z=np.where(obj>0,.2+.26*np.clip(dd/16,0,1)**.6,Z)
pd=cv2.distanceTransform(plat,cv2.DIST_L2,5);Z=np.where(plat>0,.3+.22*np.clip(pd/5,0,1),Z);cd=cv2.distanceTransform(cards,cv2.DIST_L2,5);Z=np.where(cards>0,.72+.08*np.clip(cd/2.5,0,1),Z);bas=[X(944),Y(1203),X(1133),Y(1268)];Z[bas[1]:bas[3],bas[0]:bas[2]]=.8
Z=cv2.GaussianBlur(Z.astype(np.float32),(0,0),.7);cv2.imwrite('site/relief.png',(Z*255).astype(np.uint8));print('cartouches non detoures',bad,'/',len(T));cv2.imwrite('rel.jpg',(Z*255).astype(np.uint8))
