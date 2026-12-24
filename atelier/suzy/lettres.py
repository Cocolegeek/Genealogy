# casse : lettres et chiffres prelevés sur l'arbre, et composition d'une ligne
from encre import *
def G(x0,y0,x1,y1,base,ech=1.,seuil=.74,points=(),plein=True,cg=0,cd=0,canal=None,garde=None,sauf=(),tout=False,rot=0.,faible=()):
    """prelève l'encre du rectangle ; cg/cd : le trait est coupé à gauche/droite (rampe douce) ; points : rectangles en plus (point du i) ; garde : fonction (T)->T"""
    M=14;T=transp(x0-M,y0-M,x1+M,y1+M);t=T.min(2) if canal is None else T[...,canal];m=(t<seuil).astype(np.uint8)
    for a,b,c,d,s2,gain in faible:   # partie pale du trait : seuil plus fin, densite renforcee
        z=np.zeros(t.shape,np.float32);z[b-y0+M:d-y0+M,a-x0+M:c-x0+M]=1;m|=((cv2.GaussianBlur(t,(0,0),.8)<s2)&(z>0)).astype(np.uint8);z=cv2.GaussianBlur(z,(0,0),1.5)[...,None];T=T*(1-z)+(1-(1-T)*gain)*z
    zone=np.zeros_like(m);zone[M:-M,M:-M]=1
    for a,b,c,d in points:zone[max(0,b-y0+M):d-y0+M,max(0,a-x0+M):c-x0+M]=1
    for a,b,c,d in sauf:zone[max(0,b-y0+M):d-y0+M,max(0,a-x0+M):c-x0+M]=0
    n,l,s,_=cv2.connectedComponentsWithStats(m*zone,connectivity=8);ok=np.zeros(n,bool);ok[1+np.argmax(s[1:,4])]=True   # la lettre, sans les voisines
    if tout:ok[1:]=s[1:,4]>=14
    for a,b,c,d in points:ok[[i for i in np.unique(l[max(0,b-y0+M):d-y0+M,max(0,a-x0+M):c-x0+M]) if i and s[i,4]>=6]]=True
    m=ok[l].astype(np.uint8)
    if plein:   # petits eclats de lumiere dans le trait
        c=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)));tr=((c>0)|(m>0)).astype(np.uint8);dedans=cv2.erode(tr,np.ones((3,3),np.uint8));mi=cv2.GaussianBlur(cv2.erode(T,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))),(0,0),.8)
        k=cv2.GaussianBlur(dedans.astype(np.float32),(0,0),.7)[...,None];T=T*(1-k)+np.minimum(T,mi)*k;m=tr
    al=cv2.GaussianBlur(cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))).astype(np.float32),(0,0),1.3)
    if cg:al[:,:M+cg]*=0;al[:,M+cg:M+cg+3]*=np.array([.25,.5,.8])
    if cd:al[:,al.shape[1]-M-cd:]=0;al[:,al.shape[1]-M-cd-3:al.shape[1]-M-cd]*=np.array([.8,.5,.25])
    if garde:T=garde(T)
    T=1+(np.minimum(T,1.04)-1)*al[...,None]
    b=base-(y0-M)
    if ech!=1:
        T=cv2.resize(T,None,fx=ech,fy=ech,interpolation=cv2.INTER_CUBIC if ech>1 else cv2.INTER_AREA);b*=ech
    if rot:T=cv2.warpAffine(T,cv2.getRotationMatrix2D((T.shape[1]/2,float(b)),rot,1),(T.shape[1],T.shape[0]),flags=cv2.INTER_CUBIC,borderValue=(1,1,1))
    e=(T.min(2)<.8);xs=np.where(e.any(0))[0];return dict(T=T,b=b,g=int(xs[0]),d=int(xs[-1]))
def pose(C,p,x,y):
    """multiplie le papier C (float) par la transparence du trait, bord gauche de l'encre en x, ligne de base en y (sous-pixel)"""
    T=p['T'];ox,oy=x-p['g'],y-p['b'];ix,iy=int(np.floor(ox)),int(np.floor(oy));T=cv2.warpAffine(T,np.float32([[1,0,ox-ix],[0,1,oy-iy]]),(T.shape[1]+1,T.shape[0]+1),flags=cv2.INTER_CUBIC,borderValue=(1,1,1))
    a,b=max(0,-iy),max(0,-ix);h=min(T.shape[0],C.shape[0]-iy);w=min(T.shape[1],C.shape[1]-ix);z=C[iy+a:iy+h,ix+b:ix+w];np.minimum(z,z*T[a:h,b:w],out=z) if False else np.multiply(z,T[a:h,b:w],out=z)
    return x+p['d']-p['g']
def ligne(C,L,x,y,pente=0.):
    x0=x
    for p,ec,dy in L:x=pose(C,p,x+ec,y+dy+(x+ec-x0)*pente)
    return x
N={ # noirs
'1a':G(2258,5715,2312,5785,5775),'6':G(7503,5744,7545,5798,5794),'/a':G(2370,5720,2412,5792,5775),'7a':G(3812,4924,3871,5000,4992),'/b':G(2460,5708,2499,5796,5776),'1b':G(3636,4926,3692,4992,4991),
'9':G(7458,5738,7498,5800,5792),'3a':G(7538,5608,7580,5664,5660),'5':G(7524,3668,7572,3727,3722),'-a':G(7600,5634,7632,5650,5655),
'E':G(3940,4922,4006,4992,4990),'vreux':G(4000,4940,4212,4996,4983),'(a':G(4230,4935,4264,5012,4990),'2a':G(4255,4938,4316,4992,4989),'7b':G(4316,4938,4366,4998,4989,cd=2),')a':G(4353,4936,4390,5004,4990),
'2b':G(7144,5602,7191,5650,5646),'8':G(2420,5715,2466,5774,5769),'/c':G(7222,5602,7260,5684,5655),'1c':G(7264,5730,7316,5786,5782),'2c':G(7318,5742,7354,5784,5780),'/d':G(7354,5740,7386,5800,5785),
'2d':G(2266,5582,2324,5642,5638),'0':G(7484,5618,7534,5662,5656),'2e':G(6289,4928,6341,4986,4980,garde=lambda T:np.repeat(np.clip(T.min(2,keepdims=True),.02,1.04)**1.45,3,2)),'2f':G(2424,5588,2482,5642,5638),'-b':G(2768,5616,2806,5636,5640),
'a':G(4812,3672,4850,3706,3701,cd=1),'i':G(2297,3742,2330,3810,3804,points=[(2306,3744,2320,3760)],cg=3,cd=2),'n':G(2226,3660,2272,3704,3695,cg=5,cd=1),'t':G(7196,3656,7246,3728,3721,cg=3),
'C':G(4358,3622,4410,3700,3694,sauf=[(4397,3674,4412,3702),(4400,3660,4412,3702)]),'y':G(4850,3664,4908,3748,3702,cg=3),'r1':G(2256,3774,2300,3810,3804,cg=6,cd=2),
's':G(7298,3682,7340,3732,3727),'u':G(4098,4948,4152,4988,4982,cg=4,cd=1),'r2':G(4038,4944,4074,4988,4982,cg=5,cd=1),
'L':G(2152,3624,2194,3704,3699,cd=1),'oi':G(7234,3690,7304,3730,3725,points=[(7288,3678,7302,3692)]),'e':G(7335,3688,7384,3726,3720),'r3':G(2950,5594,2986,5636,5630,cg=4,cd=1),
'(b':G(2353,3632,2402,3720,3700),'3b':G(3754,4928,3800,4990,4990),'7c':G(3202,5590,3258,5660,5642,cd=0),')b':G(3246,5574,3286,5656,5642)}
def noircit(T):   # encre rouge -> encre noire : densite du vert, etalee pour toutes les couleurs
    d=cv2.GaussianBlur(cv2.dilate(np.clip(1-T[...,1],0,1),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))),(0,0),1.1);d=np.clip((d-.13)/.14,0,1);d=cv2.GaussianBlur(d,(0,0),.7);return np.dstack([1-d*.93]*3)
N['S']=G(8916,4424,8978,4524,4517,ech=.70,seuil=.86,garde=noircit,plein=False)

# encre rouge des prenoms et noms de femmes : densites mesurees sur l'arbre (bleu .90, vert 1, rouge .33)
def en_rouge(canal,force,g=1.,bas=.06,rr=.31,rb=.90,grain=0.):
    def f(T):
        d=np.clip((1-T[...,canal]-bas)/(1-bas),0,1)**g*force
        if grain:d=d*np.clip(1+grain*cv2.GaussianBlur(np.random.default_rng(3).normal(size=d.shape).astype(np.float32),(0,0),1.3)*4,.45,1.5)
        return np.exp(-np.dstack([d*rb,d,d*rr])).astype(np.float32)
    return f
def renforce(k,net=0.):   # rouge deja rouge : densite x k, un peu plus nette apres agrandissement
    def f(T):
        D=-np.log(np.clip(T,.05,1))
        if net:D=np.clip(D+net*(D-cv2.GaussianBlur(D,(0,0),2)),0,3)
        return np.exp(-D*k).astype(np.float32)
    return f
bl=en_rouge(2,.95,.75,rr=.25,rb=.86)
R={'B':G(4886,5256,5012,5448,5440,canal=2,garde=bl,plein=False,rot=.7),'L':G(5030,5256,5140,5448,5438,canal=2,garde=bl,plein=False,rot=-.6),'O':G(5156,5284,5276,5448,5438,canal=2,garde=bl,plein=False,rot=8),'T':G(5312,5276,5446,5452,5442,canal=2,garde=bl,plein=False,rot=.8),
'Suzanne':G(4319,976,4584,1094,1042,ech=1.3,seuil=.86,garde=en_rouge(1,1.5,.95,.05),plein=False,tout=True,sauf=[(4358,1002,4391,1050)],faible=[(4394,1007,4417,1021,.955,2.4)]),
'u2':G(2284,3298,2320,3338,3331,seuil=.86,garde=renforce(.95),plein=False,cg=2,cd=1,ech=1.26,rot=-3),
'Lucienne':G(7342,5134,7668,5242,5225,ech=.99,seuil=.8,canal=2,garde=en_rouge(2,.74,.7,.14),plein=False,tout=True,rot=.4),
'd':G(2070,3252,2110,3342,3331,seuil=.86,garde=renforce(.85),plein=False,cg=3,cd=2),'i':G(2374,3292,2406,3334,3327,seuil=.86,garde=renforce(.85),plein=False,cg=3),
't':G(3893,4400,3950,4486,4478,seuil=.86,garde=renforce(1.),plein=False,cg=3,sauf=[(3928,4438,3960,4490),(3932,4390,3962,4412)]),'e':G(4028,4444,4100,4494,4482,seuil=.86,garde=renforce(1.),plein=False,cg=4),
'S':G(8916,4424,8978,4524,4517,seuil=.86,garde=renforce(1.),plein=False,ech=.96),'u':G(7386,5180,7436,5226,5220,seuil=.8,garde=en_rouge(1,.66,.8,.14),plein=False,tout=True,ech=.92),
'z':G(4391,1004,4430,1096,1042,seuil=.88,garde=en_rouge(1,1.5,.95,.05),plein=False,tout=True,ech=1.3,cd=3,rot=-2,faible=[(4394,1007,4417,1021,.955,2.4),(4398,1056,4430,1096,.93,1.35)]),'y':G(4850,3664,4908,3748,3702,cg=3,ech=1.28,garde=lambda T:en_rouge(1,.70,1.3,.12,grain=.30)(cv2.GaussianBlur(cv2.dilate(T,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))),(0,0),.9))),
'pt':G(3940,4396,3960,4408,4412,seuil=.86,garde=renforce(.9),plein=False,ech=.62,rot=12),'g':G(1940,3246,1966,3292,3270,seuil=.86,garde=en_rouge(1,.98,.75,.04),plein=False,ech=.74,rot=10)}
