# page privee (256 Mo maximum) : les fichiers "Avec Suzy" reprennent les morceaux identiques de l'original ; seules les lignes modifiees sont ajoutees. Aucune perte.
import json,re,os,io,zlib,struct,base64,numpy as np,img2pdf,glob
from PIL import Image,ImageCms,ImageFilter
Image.MAX_IMAGE_PIXELS=None
D='prive/';F='fichiers/Arbre_genealogique_BLOT';b6=lambda b:base64.b64encode(b).decode();sig=b'\x89PNG\r\n\x1a\n';ch=lambda t,d:struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d));mo=lambda n:f'{n/1e6:.0f}\u00a0Mo'
O=Image.open('final.png').convert('RGB');S=Image.open('suzy/final_suzy.png').convert('RGB');A,V=np.asarray(O),np.asarray(S);H,W=A.shape[:2];p=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
def lit_png(f):
    raw=open(f,'rb').read();pos=8;idat=[];avant=b''
    while pos<len(raw):
        n,t=struct.unpack('>I4s',raw[pos:pos+8])
        if t==b'IDAT':idat.append(raw[pos+8:pos+8+n])
        elif t!=b'IEND':avant+=raw[pos:pos+12+n]
        pos+=12+n
    assert avant[16:21]==b'\x08\x02\x00\x00\x00';return avant,bytearray(zlib.decompress(b''.join(idat)))
def lig(R,y,sub=False):
    c=R[y].astype(np.int16);up=R[y-1].astype(np.int16) if y else np.zeros_like(c);g=np.zeros_like(c);g[1:]=c[:-1];ug=np.zeros_like(c);ug[1:]=up[:-1]
    if sub:cand=[(1,c-g)]
    else:
        pa,pb,pc=np.abs(up-ug),np.abs(g-ug),np.abs(g+up-2*ug);pr=np.where((pa<=pb)&(pa<=pc),g,np.where(pb<=pc,up,ug));cand=[(1,c-g),(2,c-up),(3,c-(g+up)//2),(4,c-pr)]
    f,q=min(cand,key=lambda z:np.abs(((z[1]&255)+128)%256-128).sum());return bytes([f])+(q&255).astype(np.uint8).tobytes()
def seg(px,ln,a,b):
    c=zlib.compressobj(9,zlib.DEFLATED,-15,9);return c.compress(bytes(px[a*ln:b*ln]))+c.flush(zlib.Z_FULL_FLUSH)
def fichier(nom,w,lignes,px_,segs,avant=None):   # un vrai PNG fait de ces segments ; renvoie [nom, debut, longueur] pour chacun
    deb=sig+(avant or ch(b'IHDR',struct.pack('>IIBBBBB',w,lignes,8,2,0,0,0)));open(D+nom,'wb').write(deb+ch(b'IDAT',b'\x78\xda'+b''.join(segs)+b'\x03\x00'+struct.pack('>I',zlib.adler32(px_)))+ch(b'IEND',b''));o=len(deb)+10;r=[]
    for z in segs:r.append([nom,o,len(z)]);o+=len(z)
    return r
lit=lambda x:base64.b64decode(x) if isinstance(x,str) else open(D+x[0],'rb').read()[x[1]:x[1]+x[2]]
def recette(avant,parts,px):
    r=[b6(sig+avant+ch(b'IDAT',b'\x78\xda'))]
    for x in parts:z=lit(x);r+=[b6(struct.pack('>I4s',len(z),b'IDAT')),x,b6(struct.pack('>I',zlib.crc32(b'IDAT'+z)))]
    return r+[b6(ch(b'IDAT',b'\x03\x00'+struct.pack('>I',zlib.adler32(bytes(px))))+ch(b'IEND',b''))]
def deux(avant,px,R1,R2,c0,c1,bornes):
    ln=R1.shape[1]*3+1
    for y in bornes:
        if 0<y<R1.shape[0]:px[y*ln:(y+1)*ln]=lig(R1,y,True)
    q=bytearray(px);d=np.where((R1!=R2).any((1,2)))[0];assert c0<=d.min() and d.max()<c1
    for y in range(c0,min(c1,d.max()+2)):q[y*ln:(y+1)*ln]=lig(R2,y,y==c0)
    return q,ln
def verif(r,R,n):b=b''.join(map(lit,r));assert np.array_equal(np.asarray(Image.open(io.BytesIO(b)).convert('RGB')),R),n;print(n,'identique',round(len(b)/1e6,1),'Mo');return len(b)
d=np.where((A!=V).any((1,2)))[0];c0,c1=d.min()//16*16,-(-(d.max()+2)//16)*16;print('lignes modifiees',c0,c1)
h=open(D+'index.html',encoding='utf8').read();f=json.loads(re.search(r'FICHIERS=(\[\[.*?\]\]),P=',h)[1]);lim=[round(H*k/5) for k in range(6)]
# PNG 10K
avant,px=lit_png('site/'+F+'_original.png');q,ln=deux(avant,px,A,V,c0,c1,lim[1:-1]+[c0,c1]);aa=lambda P,a,b:bytes(P[a*ln:b*ln])
b13=sum((fichier(f'fichiers/bande-{k_+1}.png',W,lim[k_+1]-lim[k_],aa(px,lim[k_],lim[k_+1]),[seg(px,ln,lim[k_],lim[k_+1])]) for k_ in range(3)),[]);b4=fichier('fichiers/bande-4.png',W,lim[4]-lim[3],aa(px,lim[3],lim[4]),[seg(px,ln,lim[3],c0),seg(px,ln,c0,lim[4])]);b5=fichier('fichiers/bande-5.png',W,H-lim[4],aa(px,lim[4],H),[seg(px,ln,lim[4],c1),seg(px,ln,c1,H)])
os.makedirs(D+'suzy',exist_ok=True)
for x in glob.glob(D+'suzy/bande*')+glob.glob(D+'suzy/Arbre*'):os.remove(x)
bs=fichier('suzy/bande.png',W,c1-c0,aa(q,c0,c1),[seg(q,ln,c0,c1)]);N='suzy/Arbre_genealogique_BLOT_avec_Suzy'
r1=recette(avant,b13+b4+b5,px);r2=recette(avant,b13+b4[:1]+bs+b5[1:],q);t1=verif(r1,A,'PNG 10K original');t2=verif(r2,V,'PNG 10K Suzy');del px,q
# PNG 4K
k=lambda i:i.resize((3840,round(3840*H/W)),Image.LANCZOS).filter(ImageFilter.UnsharpMask(.7,45,2));K1,K2=np.asarray(k(O)),np.asarray(k(S));av,px=lit_png('site/'+F+'_Ultra_4K.png');d=np.where((K1!=K2).any((1,2)))[0];e0,e1=d.min(),d.max()+2;q,ln=deux(av,px,K1,K2,e0,e1,[e0,e1]);n4=len(K1)
o4=fichier(F+'_Ultra_4K.png',3840,n4,bytes(px),[seg(px,ln,0,e0),seg(px,ln,e0,e1),seg(px,ln,e1,n4)],av);s4=fichier('suzy/bande-4k.png',3840,e1-e0,bytes(q[e0*ln:e1*ln]),[seg(q,ln,e0,e1)]);assert np.array_equal(np.asarray(Image.open(D+F+'_Ultra_4K.png').convert('RGB')),K1);r4=recette(av,o4[:1]+s4+o4[2:],q);t4=verif(r4,K2,'PNG 4K Suzy')
# JPG : un marqueur de reprise par ligne de blocs, memes pixels que le JPG du site
def jpg(i):
    b=io.BytesIO();i.save(b,'JPEG',quality=95,subsampling=0,dpi=(300,300),icc_profile=p,restart_marker_rows=1);b=b.getvalue();s=b.index(b'\xff\xda');s+=2+struct.unpack('>H',b[s+2:s+4])[0];m=[s]+[x.end() for x in re.finditer(rb'\xff[\xd0-\xd7]',b[s:])];return b,[s]+[s+x for x in m[1:]]
j1,m1=jpg(O);j2,m2=jpg(S);assert len(m1)==len(m2)==-(-H//8);a,b=c0//8,c1//8;assert j1[:m1[a]]==j2[:m2[a]] and j1[m1[b]:]==j2[m2[b]:];open(D+F+'_HD.jpg','wb').write(j1);assert np.array_equal(np.asarray(Image.open('site/'+F+'_HD.jpg')),np.asarray(Image.open(io.BytesIO(j1))))
i=j1.index(b'\xff\xc0');hd=j1[:i+5]+struct.pack('>H',c1-c0)+j1[i+7:m1[0]];open(D+'suzy/bande.jpg','wb').write(hd+j2[m2[a]:m2[b]-2]+b'\xff\xd9');cor=b6(j2[m2[b]-2:m2[b]]);rj=[[F+'_HD.jpg',0,m1[a]],['suzy/bande.jpg',len(hd),m2[b]-2-m2[a]],cor,[F+'_HD.jpg',m1[b],len(j1)-m1[b]]];assert b''.join(map(lit,rj))==j2;print('JPG Suzy identique')
def pdf(j,titre):
    x=img2pdf.convert(j,layout_fun=img2pdf.get_layout_fun((img2pdf.mm_to_pt(594),img2pdf.mm_to_pt(420)),fit=img2pdf.FitMode.into),title=titre);i=x.find(j[:4000]);assert x[i:i+len(j)]==j;return x[:i],x[i+len(j):],len(x)
u,w_,n1=pdf(j1,'Arbre généalogique de Jacques Blot');f[0]=['PNG 10K',mo(t1),F+'_original.png',r1];f[1][1]=mo(os.path.getsize(D+F+'_Ultra_4K.png'));f[2][1]=mo(len(j1));f[3]=['PDF A2',mo(n1),F+'_impression.pdf',[b6(u),[F+'_HD.jpg',0,len(j1)],b6(w_)]]
u,w_,n2=pdf(j2,'Arbre généalogique de Jacques et Suzanne Blot');FS=[['PNG 10K',mo(t2),N+'_original.png',r2],['PNG 4K',mo(t4),N+'_Ultra_4K.png',r4],['JPG 10K',mo(len(j2)),N+'_HD.jpg',rj],['PDF A2',mo(n2),N+'_impression.pdf',[b6(u)]+rj+[b6(w_)]]]
json.dump(FS,open('suzy/fichiers_prive.json','w'),ensure_ascii=False);h=re.sub(r'FICHIERS=\[\[.*?\]\],P=',lambda m:'FICHIERS='+json.dumps(f,ensure_ascii=False)+',P=',h);open(D+'index.html','w',encoding='utf8').write(h)
import subprocess,sys;subprocess.run([sys.executable,'pages.py'],check=True)
print('total',round(sum(os.path.getsize(os.path.join(r,x)) for r,_,l in os.walk(D) for x in l)/1048576,1),'Mio',{x:round(os.path.getsize(D+'suzy/'+x)/1e6,1) for x in os.listdir(D+'suzy') if 'bande' in x})
