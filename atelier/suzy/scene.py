# version "Avec Suzy" : Jacques decale a gauche (88 %), Suzanne a sa droite. Tout vient de l'image d'origine : papier, traits, ciel, tronc, lettres.
import sys;sys.path.insert(0,'suzy')
from lettres import *
exec(open('suzy/texte.py',encoding='utf8').read())
rng=np.random.default_rng(7)
X0,Y0,X1,Y1=4660,4980,5760,6460            # zone de travail autour de Jacques, dans l'image d'origine
J=A[Y0:Y1,X0:X1].copy();h,w=J.shape[:2];gris=cv2.cvtColor(J,cv2.COLOR_BGR2GRAY)
EL=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
def rempli(sx,sy,s):
    b=(cv2.GaussianBlur(gris,(0,0),1.2)<s).astype(np.uint8);b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,EL(7));m=np.zeros((h+2,w+2),np.uint8);cv2.floodFill(b.copy(),m,(sx-X0,sy-Y0),2,flags=4|cv2.FLOODFILL_MASK_ONLY|(1<<8));z=m[1:-1,1:-1]
    n,l,st,_=cv2.connectedComponentsWithStats(1-z)
    for i in range(1,n):
        x,y,a,c=st[i][:4]
        if x>0 and y>0 and x+a<w and y+c<h and st[i,4]<60000:z[l==i]=1
    return z
carte=rempli(5000,5120,150);boite=rempli(5650,6200,150)

boite=cv2.fillConvexPoly(np.zeros_like(boite),cv2.convexHull(cv2.findNonZero(boite)),1)
def doux(m,s=.9):return cv2.GaussianBlur(m.astype(np.float32),(0,0),s)
def bord(z,g,d,ht,b,seuil=135):
    """ajoute au papier le trait d'encre qui l'entoure, dans la limite de g/d/ht/b pixels"""
    k=np.zeros((2*max(ht,b)+1,2*max(g,d)+1),np.uint8);cy,cx=k.shape[0]//2,k.shape[1]//2;cv2.ellipse(k,(cx,cy),(g,ht),0,180,270,1,-1);cv2.ellipse(k,(cx,cy),(d,ht),0,270,360,1,-1);cv2.ellipse(k,(cx,cy),(d,b),0,0,90,1,-1);cv2.ellipse(k,(cx,cy),(g,b),0,90,180,1,-1);k=k[::-1,::-1].copy()
    e=z|((gris<seuil)&(cv2.dilate(z,k)>0)).astype(np.uint8);e=cv2.morphologyEx(e,cv2.MORPH_CLOSE,EL(5));e=cv2.morphologyEx(e,cv2.MORPH_OPEN,EL(9))
    return (cv2.GaussianBlur(e.astype(np.float32),(0,0),4)>.5).astype(np.uint8)|cv2.erode(e,EL(3))
CX=bord(carte,8,17,8,14)
for cote in(0,1):   # bords gauche et droit : trait regulier, sans les bouts d'epee ou de bouclier qui le touchent
    ys=np.arange(5050-Y0,5890-Y0);xx=np.array([np.where(CX[y])[0][-cote] for y in ys]).astype(float);g_=np.ones(len(ys),bool)
    for _ in range(6):co=np.polyfit(ys[g_],xx[g_],4);e_=xx-np.polyval(co,ys);g_=np.abs(e_)<2.2
    for y,q in zip(ys,np.polyval(co,ys)):
        if cote:CX[y,int(round(q))+2:]=0
        else:CX[y,:int(round(q))-1]=0
BX=bord(boite,7,7,6,7)
# talus vert sous le cartouche : bout droit d'origine, bout gauche = son reflet (le vrai est traverse par une hampe)
pd=np.array([(5560,5960),(5590,5984),(5603,5972),(5617,5983),(5643,6018),(5668,6048),(5690,6069),(5560,6069)]);pg=pd.copy();pg[:,0]=10418-pd[:,0]
tal=np.zeros((h,w),np.uint8);O=np.array([X0,Y0])
for q in(pd,pg):cv2.fillPoly(tal,[(q-O).astype(np.int32)],1)
cv2.fillPoly(tal,[(np.array([(4840,5960),(5575,5960),(5575,6069),(4840,6069)])-O).astype(np.int32)],1)
tal=cv2.erode(tal,EL(9));F=J.astype(np.float32);M=F.copy();ax=2*5209-2*X0;xs=np.arange(w);src=ax-xs;ok=(src>=0)&(src<w);refl=F.copy();refl[:,ok]=F[:,src[ok]]
rg=np.clip((4885-X0-xs)/24.,0,1)[None,:,None].astype(np.float32);M=F*(1-rg)+refl*rg
mCX=doux(CX)[...,None];mBX=doux(BX)[...,None];mT=doux(tal)[...,None]
def unite(carteim,boiteim):
    U=M*(1-mCX)+carteim*mCX;U=U*(1-mBX)+boiteim*mBX;al=1-(1-mT)*(1-mCX)*(1-mBX);return U,al[...,0]
FB=F.copy();z=FB[6058-Y0:6080-Y0,5655-X0:5706-X0];s_=(z.max(2)-z.min(2))>26;s_&=z.mean(2)<205;s_=cv2.GaussianBlur(cv2.dilate(s_.astype(np.uint8),EL(3)).astype(np.float32),(0,0),.8)[...,None];z[:]=z*(1-s_)+np.minimum(z.mean(2,keepdims=True)*.45,60)*s_   # reste de tambour sur le coin de la case
UJ,al=unite(F,FB)
# papier vierge pour Suzanne : fond doux de chaque papier + grain preleve dans les zones sans ecriture du cartouche
def fond(z,s):
    e=((gris>cv2.GaussianBlur(cv2.dilate(gris,EL(31)),(0,0),15)-30)&(cv2.erode(z,EL(13))>0)).astype(np.uint8);e=cv2.erode(e,EL(9)).astype(np.float32);W=cv2.GaussianBlur(e,(0,0),s)+1e-5
    return np.dstack([cv2.GaussianBlur(F[...,k]*e,(0,0),s)/W for k in range(3)])
fc=fond(carte,34);fb=fond(boite,34);grain=F-cv2.GaussianBlur(F,(0,0),10)
def tapis(H_,W_,t=170,pas=112):
    ac=np.zeros((H_+t,W_+t,3),np.float32);p2=np.zeros((H_+t,W_+t,1),np.float32);r=np.clip(np.minimum(np.arange(t)+1,np.arange(t)[::-1]+1)/(t-pas),0,1);wi=np.outer(np.sin(r*np.pi/2),np.sin(r*np.pi/2))[...,None].astype(np.float32)
    Zs=[(5048,5236-t),(5428,5640-t)]
    for y in range(0,H_,pas):
        for x in range(0,W_,pas):
            a,b=Zs[rng.integers(2)];sy=rng.integers(a,max(a+1,b))-Y0;sx=rng.integers(4815,5585-t)-X0;g=grain[sy:sy+t,sx:sx+t]
            if rng.integers(2):g=g[:,::-1]
            ac[y:y+t,x:x+t]+=g*wi;p2[y:y+t,x:x+t]+=wi*wi
    return .72*(ac/np.sqrt(np.maximum(p2,1e-3)))[:H_,:W_]
tp=tapis(h,w)
def vierge(z,f,flip):
    if flip:   # le fond est retourne pour que les deux papiers ne soient pas jumeaux
        xs_=np.where(z.any(0))[0];c2=xs_[0]+xs_[-1];ix=np.clip(c2-np.arange(w),0,w-1);f=.5*f+.5*f[:,ix]
    k=doux(cv2.erode(z,EL(21)),5);b_=np.zeros_like(k);b_[6374-Y0:6414-Y0,4822-X0:4962-X0]=1;b_[6075-Y0:6092-Y0,5036-X0:5110-X0]=1;k=np.maximum(k,cv2.GaussianBlur(b_,(0,0),1.2))[...,None];return FB*(1-k)+(f+tp)*k
cS=vierge(carte,fc,True);bS=vierge(boite,fb,True)
bS[6406-Y0:6428-Y0,4926-X0:4962-X0]=bS[6406-Y0:6428-Y0,4970-X0:5006-X0]   # pied du q de Jacqueline sur le trait du bas
noms(cS,4775-X0,5022-Y0);dates(bS,4720-X0,6068-Y0)
US,_=unite(cS,bS)
# leger tremble du trait, pour que les deux contours ne soient pas superposables
def lisse(s,a):
    q=cv2.GaussianBlur(rng.normal(size=(h,w)).astype(np.float32),(0,0),s);return q/np.abs(q).max()*a
gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32));mx,my=gx+lisse(80,4.5),gy+lisse(80,3.6)
US=cv2.remap(US,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);aS=cv2.remap(al,mx,my,cv2.INTER_LINEAR)
# decor derriere : ciel (morceau de ciel situe juste au-dessus, retourne) et tronc + cadre (morceau voisin)
V=A.copy();DY=1062;c0,c1,l0,l1=4560,5860,4900,6112
morc=lambda dy:A[np.clip(np.arange(l0,l1)-dy,3960,4985)][:,c0:c1][:,::-1].astype(np.float32);yl=np.arange(l0,l1)[:,None,None]
w1_=np.clip((yl-5030)/50.,0,1).astype(np.float32);w2_=np.clip((yl-5985)/50.,0,1).astype(np.float32);q0,q1,q2=morc(700),morc(DY),morc(1240);mo=lambda q:cv2.GaussianBlur(q,(0,0),16)
g0,g1,g2_=q0-mo(q0),q1-mo(q1),q2-mo(q2);sky=mo(q1)+g0*np.sqrt(1-w1_)+g1*np.sqrt(w1_*(1-w2_))+g2_*np.sqrt(w2_)   # trois morceaux de ciel fondus, sans symetrie
vrai=A[l0:l1,c0:c1].astype(np.float32)
vieux=np.zeros(A.shape[:2],np.uint8);vieux[Y0:Y1,X0:X1]=cv2.dilate(CX|BX|tal,EL(23));vz=vieux[l0:l1,c0:c1]
def est_ciel(q,m=19):
    g2=cv2.cvtColor(q.astype(np.uint8),cv2.COLOR_BGR2GRAY);sat=q.max(2)-q.min(2);return cv2.erode(((cv2.GaussianBlur(g2,(0,0),2)>196)&(cv2.GaussianBlur(sat,(0,0),3)<48)).astype(np.uint8),EL(m))
clair=est_ciel(vrai);val=((cv2.dilate(vz,EL(15))==0)&(clair>0)).astype(np.float32)
def prolonge(q,val,ss=((260,None),(70,.03),(26,.06))):   # valeur douce, prolongee depuis les bords visibles, du plus large au plus fin
    L=None
    for s,e in ss:
        n_=cv2.GaussianBlur(q*(val[...,None] if q.ndim==3 else val),(0,0),s);w_=cv2.GaussianBlur(val,(0,0),s);w_=w_[...,None] if q.ndim==3 else w_
        L=n_/(w_+1e-6) if L is None else (n_+e*L)/(w_+e)
    return L
lfd=prolonge(vrai,val);cs=est_ciel(sky,9).astype(np.float32);B_=lambda q,s:cv2.GaussianBlur(q,(0,0),s);hf=0
for a_,b_ in((0,1.6),(1.6,4),(4,16)):   # grain du ciel, par finesse, a la force exacte du ciel voisin
    bs=(sky if not a_ else B_(sky,a_))-B_(sky,b_);bv=(vrai if not a_ else B_(vrai,a_))-B_(vrai,b_)
    ev=np.sqrt(prolonge((bv**2).mean(2),val,((200,None),(60,.05))));es=np.sqrt(prolonge((bs**2).mean(2),cs,((200,None),(40,.05))));hf=hf+bs*np.clip(ev/np.maximum(es,.3),.2,1.3)[...,None]
dist=cv2.distanceTransform(1-vz,cv2.DIST_L2,5);bruit=cv2.GaussianBlur(rng.normal(size=dist.shape).astype(np.float32),(0,0),22);bruit/=bruit.std();fl=np.clip(1-(dist-4)/(75+22*bruit),0,1);fl=fl*fl*(3-2*fl);dc=np.where(vz>0,1,fl*cv2.GaussianBlur(cv2.erode(clair,EL(9)).astype(np.float32),(0,0),4))
py_,px_=5047-l0,4826-c0;hf[py_-10:py_+11,px_-10:px_+11]=hf[py_-10:py_+11,px_+30:px_+51];dc=dc*np.clip((np.arange(l0,l1)[:,None]-l0-2)/22.,0,1)   # ni grain isole trop sombre, ni arret net en haut
k=cv2.GaussianBlur(dc.astype(np.float32),(0,0),1.5)[...,None];V[l0:l1,c0:c1]=np.clip(vrai*(1-k)+(lfd+hf)*k,0,255).round().astype(np.uint8)
# pointe de lance dont le drapeau passe derriere Jacques : remplacee par le ciel voisin
a_,b_,c_,d_=4240,5230,4480,5470;z=V[b_:d_,a_:c_].astype(np.float32);m_=np.zeros(z.shape[:2],np.uint8);cv2.fillPoly(m_,[np.array([(4334,5330),(4362,5332),(4404,5372),(4404,5412),(4378,5410),(4338,5352)])-[a_,b_]],1);v_=((cv2.dilate(m_,EL(9))==0)&(est_ciel(z,13)>0)).astype(np.float32);sr=V[b_-96:d_-96,a_:c_].astype(np.float32);m2=cv2.GaussianBlur(cv2.dilate(m_,EL(5)).astype(np.float32),(0,0),2.2)[...,None]
V[b_:d_,a_:c_]=np.clip(z*(1-m2)+(prolonge(z,v_,((60,None),(18,.05)))+sr-B_(sr,14))*m2,0,255).round().astype(np.uint8)
# bord superieur du tronc (morceau pris a droite, x 6778-6968) puis tronc et cadre (morceau pris juste a gauche)
def mult(sx0,sy0,sx1,sy1,dx,dy):
    s=A[sy0:sy1,sx0:sx1].astype(np.float32);pc=np.median(s[:18].reshape(-1,3),0);T=np.minimum(s/pc,1.02);n_,l_,st_,_=cv2.connectedComponentsWithStats((T.min(2)<.8).astype(np.uint8),connectivity=8);tr=cv2.dilate((l_==1+np.argmax(st_[1:,4])).astype(np.uint8),EL(7));tr[60:]=1
    k=cv2.GaussianBlur(tr.astype(np.float32),(0,0),1.6);k[:10]=0;k[:,:3]=0;k[:,-3:]=0;k=k[...,None];z=V[sy0+dy:sy1+dy,sx0+dx:sx1+dx];z2=z.astype(np.float32);z[:]=np.clip(z2*(1-k)+z2*T*k,0,255).astype(np.uint8)
mult(6778,5990,6968,6140,5209-6873,32)
TX0,TX1,TY0,TY1=4588,4704,6034,6440;D=5209-(TX0+TX1)//2+4;pt=A[TY0:TY1,TX0:TX1].astype(np.float32);kt=np.zeros((TY1-TY0,TX1-TX0),np.float32);kt[96:-12,8:-8]=1;kt=cv2.GaussianBlur(kt,(0,0),4)[...,None];z=V[TY0+3:TY1+3,TX0+D:TX1+D];z[:]=np.clip(z*(1-kt)+pt*kt,0,255).astype(np.uint8)
# pose des deux ensembles
E_=.88;P=450.5;ANC=(5209-X0,6420-Y0);H,WW=A.shape[:2];R0=(4200,5100,6240,6470)
def colle(U,al,cx,cy):
    a,b,c,d=R0;Mt=np.float32([[E_,0,cx-a-E_*ANC[0]],[0,E_,cy-b-E_*ANC[1]]]);f=dict(flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
    q=cv2.warpAffine(U*al[...,None],Mt,(c-a,d-b),**f);k=np.clip(cv2.warpAffine(al,Mt,(c-a,d-b),**f),0,1)[...,None];z=V[b:d,a:c];z[:]=np.clip(z*(1-k)+q,0,255).round().astype(np.uint8)
colle(UJ,al,5209-P,6420-2);colle(US,aS,5209+P,6420+2)
if __name__=='__main__':
    cv2.imwrite('suzy/final_suzy.png',V,[cv2.IMWRITE_PNG_COMPRESSION,1]);df=np.where((V!=A).any(2));print('zone modifiee x',df[1].min(),df[1].max(),'y',df[0].min(),df[0].max())
    c=V[4600:6600,3700:6800];cv2.imwrite('/tmp/v0.png',cv2.resize(c,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
