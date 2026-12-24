# version "Avec Suzy" pour les deux pages : morceau d'image a superposer, relief 3D, telechargements (les bandes identiques a l'original sont reutilisees)
import sys;sys.path.insert(0,'suzy')
import runpy,json,re,os,io,zlib,struct,base64,shutil,cv2,numpy as np
from PIL import Image,ImageFilter,ImageCms
Image.MAX_IMAGE_PIXELS=None
S=runpy.run_path('suzy/scene.py',run_name='x');V,A=S['V'],S['A'];H,W=A.shape[:2];cv2.imwrite('suzy/final_suzy.png',V,[cv2.IMWRITE_PNG_COMPRESSION,1])
d=np.where((V!=A).any(2));x0,x1,y0,y1=d[1].min(),d[1].max()+1,d[0].min(),d[0].max()+1
D='suzy/pub';shutil.rmtree(D,ignore_errors=True);os.makedirs(D)
# 1) morceau superpose (vue 2D) : pyramide de tuiles alignee sur celle de l'arbre
rx,ry=x0//64*64-64,y0//64*64-64;rw,rh=-(-(x1+64-rx)//64)*64,-(-(y1+64-ry)//64)*64;m=64;pv=Image.fromarray(V[ry-m:ry+rh+m,rx-m:rx+rw+m,::-1]);T=1024;lv=[]
s=16
while s:
    j=pv if s==1 else pv.resize((pv.width//s,pv.height//s),Image.LANCZOS);j=j.crop((m//s,m//s,m//s+rw//s,m//s+rh//s));lv.append(j.size);l=len(lv)-1
    for y in range(0,j.height,T):
        for x in range(0,j.width,T):j.crop((x,y,min(j.width,x+T),min(j.height,y+T))).save(f'{D}/{l}-{x//T}-{y//T}.jpg',quality=95,subsampling=0)
    s//=2
# 2) vue 3D : rectangle modifie, aux trois tailles de texture
q=2048/W;gx,gy=int(x0*q-6)//16*16,int(y0*q-6)//16*16;gw,gh=-(-int(x1*q+8-gx)//16)*16,-(-int(y1*q+8-gy)//16)*16
for n,k,ql in(('3d.jpg',2,91),('3d-hd.jpg',4,90)):
    b=cv2.resize(V,(2048*k,round(H*2048*k/W)),interpolation=cv2.INTER_AREA);cv2.imwrite(f'{D}/{n}',b[gy*k:(gy+gh)*k,gx*k:(gx+gw)*k],[1,ql])
Z=cv2.imread('site/relief.png',0).astype(np.float32);k_=Z.shape[1]/W
def zf(a,b,c,e):return cv2.warpAffine(Z,np.float32([[1/k_,0,(.5/k_-.5)-a],[0,1/k_,(.5/k_-.5)-b]]),(c-a,e-b),flags=cv2.INTER_LINEAR)
a,b,c,e=int(gx/q)-8,int(gy/q)-8,int((gx+gw)/q)+8,int((gy+gh)/q)+8;B=zf(a,b,c,e);vx=cv2.dilate(S['vieux'][b:e,a:c],np.ones((25,25),np.uint8))>0;yy=np.arange(b,e)[:,None];B[vx&(yy<6062)]=0;B[vx&(yy>=6062)&(yy<6300)]=95
t=zf(6778,5990,6968,6140);sx,sy=5209-6873-a,32-b;o=B[5990+sy:6140+sy,6778+sx:6968+sx];kk=(vx[5990+sy:6140+sy,6778+sx:6968+sx]);gv=cv2.GaussianBlur(cv2.cvtColor(V[5990+32:6140+32,6778+5209-6873:6968+5209-6873],cv2.COLOR_BGR2GRAY),(0,0),3);o[kk]=0;kk=kk&(gv<150);o[kk]=np.maximum(t[kk],70)   # relief du tronc seulement la ou l'image montre du tronc
t=zf(4588,6130,4704,6440);dx=5209-(4588+4704)//2+4;o=B[6133-b:6443-b,4588+dx-a:4704+dx-a];o[:]=t
ZU=zf(S['X0'],S['Y0'],S['X1'],S['Y1']);u=S['doux']((S['CX']|S['BX']|S['tal']),1.2)
ZT=ZU.copy();ZT[(S['tal']>0)&(ZU<60)]=95;bc=cv2.erode(S['CX']|S['BX'],np.ones((3,3),np.uint8))>0;ZT[bc]=np.maximum(ZT[bc],203)
for al,cx,cy in((S['al'],5209-S['P'],6418),(S['aS'],5209+S['P'],6422)):
    Mt=np.float32([[S['E_'],0,cx-a-S['E_']*S['ANC'][0]],[0,S['E_'],cy-b-S['E_']*S['ANC'][1]]]);zz=cv2.warpAffine(ZT*al,Mt,(c-a,e-b));aa=cv2.warpAffine(al.astype(np.float32),Mt,(c-a,e-b));B=B*(1-aa)+zz
r=cv2.warpAffine(cv2.GaussianBlur(B,(0,0),1.6),np.float32([[k_,0,(a+.5)*k_-.5-gx],[0,k_,(b+.5)*k_-.5-gy]]),(gw,gh),flags=cv2.INTER_LINEAR);cv2.imwrite(D+'/relief.png',np.clip(r,0,255).astype(np.uint8))
Z2=Z.copy();Z2[gy:gy+gh,gx:gx+gw]=r;cv2.imwrite('suzy/relief_controle.png',Z2)
# 3) personnes : Jacques deplace, Suzanne ajoutee
E,P=S['E_'],S['P'];cad=lambda cx,cy:[round(cx+(4717-5209)*E),round(cy+(5020-6420)*E),round(990*E),round(1404*E)]
PJ,PS=cad(5209-P,6418),cad(5209+P,6422)
# 4) telechargements
if '--sans-fichiers' not in sys.argv:
    F=D+'/Arbre_genealogique_BLOT_avec_Suzy';im=Image.fromarray(V[...,::-1]);p=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes();import oxipng
    im.save(F+'_HD.jpg',quality=95,subsampling=0,dpi=(300,300),icc_profile=p)
    im.resize((3840,round(3840*H/W)),Image.LANCZOS).filter(ImageFilter.UnsharpMask(.7,45,2)).save(F+'_Ultra_4K.png',compress_level=1,dpi=(300,300),icc_profile=p);oxipng.optimize(F+'_Ultra_4K.png',level=3)
    raw=open('site/fichiers/Arbre_genealogique_BLOT_original.png','rb').read();pos=8;idat=[]
    while pos<len(raw):
        n,t=struct.unpack('>I4s',raw[pos:pos+8])
        if t==b'IDAT':idat.append(raw[pos+8:pos+8+n])
        pos+=12+n
    px=bytearray(zlib.decompress(b''.join(idat)));ln=W*3+1;rec=json.loads(re.search(r'FICHIERS=(\[\[.*?\]\]),P=',open('prive/index.html',encoding='utf8').read())[1])[0][3];N=sum(isinstance(x,list) for x in rec);lim=[round(H*k/N) for k in range(N+1)];R=V[...,::-1]
    def ligne_png(y,sub=False):
        c=R[y].astype(np.int16);up=R[y-1].astype(np.int16);g=np.zeros_like(c);g[1:]=c[:-1];ug=np.zeros_like(c);ug[1:]=up[:-1]
        if sub:cand=[(1,c-g)]
        else:
            pa,pb,pc=np.abs(up-ug),np.abs(g-ug),np.abs(g+up-2*ug);pr=np.where((pa<=pb)&(pa<=pc),g,np.where(pb<=pc,up,ug));cand=[(1,c-g),(2,c-up),(3,c-(g+up)//2),(4,c-pr)]
        f,q_=min(cand,key=lambda z:np.abs(((z[1]&255)+128)%256-128).sum());return bytes([f])+(q_&255).astype(np.uint8).tobytes()
    for y in lim[1:-1]:px[y*ln:(y+1)*ln]=ligne_png(y,True)
    for y in range(y0,min(H,y1+1)):
        if y not in lim:px[y*ln:(y+1)*ln]=ligne_png(y)
    ch=lambda t,q_:struct.pack('>I',len(q_))+t+q_+struct.pack('>I',zlib.crc32(t+q_));sig=b'\x89PNG\r\n\x1a\n';b6=lambda q_:base64.b64encode(q_).decode();rs=list(rec);ib=[i for i,x in enumerate(rec) if isinstance(x,list)]
    for k in range(N):
        if lim[k+1]<=y0:continue
        bl=bytes(px[lim[k]*ln:lim[k+1]*ln]);co=zlib.compressobj(9,zlib.DEFLATED,-15,9,zlib.Z_FILTERED);z=co.compress(bl)+co.flush(zlib.Z_FULL_FLUSH);deb=sig+ch(b'IHDR',struct.pack('>IIBBBBB',W,lim[k+1]-lim[k],8,2,0,0,0));n=f'bande-{k+1}.png'
        open(f'{D}/{n}','wb').write(deb+ch(b'IDAT',b'\x78\xda'+z+b'\x03\x00'+struct.pack('>I',zlib.adler32(bl)))+ch(b'IEND',b''));i=ib[k];rs[i-1]=b6(struct.pack('>I4s',len(z),b'IDAT'));rs[i]=['suzy/'+n,len(deb)+10,len(z)];rs[i+1]=b6(struct.pack('>I',zlib.crc32(b'IDAT'+z)))
    rs[-1]=b6(ch(b'IDAT',b'\x03\x00'+struct.pack('>I',zlib.adler32(bytes(px))))+ch(b'IEND',b''));del px,raw
    lit=lambda x:base64.b64decode(x) if isinstance(x,str) else open(('suzy/pub/'+x[0][5:]) if x[0].startswith('suzy/') else 'prive/'+x[0],'rb').read()[x[1]:x[1]+x[2]]
    out=b''.join(map(lit,rs));print('PNG recolle identique :',np.array_equal(np.asarray(Image.open(io.BytesIO(out)).convert('RGB')),R),round(len(out)/1e6,1),'Mo',[x[0] for x in rs if isinstance(x,list)])
    import img2pdf;jp=open(F+'_HD.jpg','rb').read();pd=img2pdf.convert(F+'_HD.jpg',layout_fun=img2pdf.get_layout_fun((img2pdf.mm_to_pt(594),img2pdf.mm_to_pt(420)),fit=img2pdf.FitMode.into),title='Arbre généalogique de Jacques et Suzanne Blot')
    i=pd.find(b'\xff\xd8\xff');n=pd.rfind(b'\xff\xd9',i)+2-i;assert pd[i:i+n]==jp;mo=lambda v:f"{v/1e6:.0f}\u00a0Mo";N_='suzy/Arbre_genealogique_BLOT_avec_Suzy'
    FI=[['PNG 10K',mo(len(out)),N_+'_original.png',rs],['PNG 4K',mo(os.path.getsize(F+'_Ultra_4K.png')),N_+'_Ultra_4K.png'],['JPG 10K',mo(len(jp)),N_+'_HD.jpg'],['PDF A2',mo(len(pd)),N_+'_impression.pdf',[b6(pd[:i]),[N_+'_HD.jpg',0,n],b6(pd[i+n:])]]];json.dump(FI,open('suzy/fichiers.json','w'),ensure_ascii=False)
FI=json.load(open('suzy/fichiers.json')) if os.path.exists('suzy/fichiers.json') else []
import hashlib
json.dump(dict(v=hashlib.md5(b''.join(open(D+'/'+f,'rb').read() for f in sorted(os.listdir(D)) if len(f)<14)).hexdigest()[:8],r=[int(v) for v in(rx,ry,rw,rh)],lv=[list(v) for v in lv],g=[int(v) for v in(gx,gy,gw,gh)],J=PJ,S=['BLOT','Suzanne Lucienne','16/7/1935','28/12/2022',*PS,0,1,'Suzy'],F=FI),open('suzy/donnees.json','w'),ensure_ascii=False)
print('morceau',rx,ry,rw,rh,'3D',gx,gy,gw,gh,PJ,PS);print({f:round(os.path.getsize(D+'/'+f)/1e6,2) for f in sorted(os.listdir(D))})

# 5) les deux pages
for d_ in('site','prive'):shutil.rmtree(d_+'/suzy',ignore_errors=True);shutil.copytree(D,d_+'/suzy')
import subprocess;subprocess.run([sys.executable,'pages.py'],check=True)
