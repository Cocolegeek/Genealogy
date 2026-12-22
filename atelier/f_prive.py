# 6) variante pour la page privee claude.ai : tuiles plus grandes (moins de fichiers), telechargements jusqu'a 32 Mo
import re,json,os,shutil
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
D='prive';shutil.rmtree(D,ignore_errors=True);os.makedirs(D+'/t');T=2048;h=open('site/index.html',encoding='utf8').read()
im=Image.open('final.png').convert('RGB');W,H=im.size;lv=json.loads(re.search(r'LV=(\[\[.*?\]\])',h)[1])
while len(lv)>1 and max(lv[1])<=T:lv.pop(0)
for l,(w,hh) in enumerate(lv):
    j=im if (w,hh)==(W,H) else im.resize((w,hh),Image.LANCZOS)
    for y in range(0,hh,T):
        for x in range(0,w,T):j.crop((x,y,min(w,x+T),min(hh,y+T))).save(f'{D}/t/{l}-{x//T}-{y//T}.jpg',quality=95,subsampling=0)
import zlib,struct,base64
b6=lambda b:base64.b64encode(b).decode();F='fichiers/Arbre_genealogique_BLOT';os.makedirs(D+'/fichiers')
f=[x[:3] for x in json.loads(re.search(r'FICHIERS=(\[\[.*?\]\]),P=',h)[1])]
# PNG sans perte : 4 bandes qui sont chacune un vrai PNG, recollees sans rien recompresser
raw=open('site/'+F+'_original.png','rb').read();pos=8;idat=[];avant=b''
while pos<len(raw):
    n,t=struct.unpack('>I4s',raw[pos:pos+8]);d=raw[pos+8:pos+8+n]
    if t==b'IDAT':idat.append(d)
    elif t!=b'IEND':avant+=raw[pos:pos+12+n]
    pos+=12+n
px=bytearray(zlib.decompress(b''.join(idat)));ln=W*3+1;assert len(px)==ln*H;N=max(4,-(-len(raw)*11//10//26000000));import numpy as np
ch=lambda t,d:struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d));sig=b'\x89PNG\r\n\x1a\n';A=np.asarray(im)
lim=[round(H*k/N) for k in range(N+1)]
for y in lim[1:-1]:   # la 1re ligne d'une bande ne doit pas dependre de la precedente : filtre "Sub"
    r=A[y].astype(np.int16);q=r.copy();q[1:]-=r[:-1];px[y*ln:(y+1)*ln]=b'\x01'+(q&255).astype(np.uint8).tobytes()
rec=[b6(sig+avant+ch(b'IDAT',b'\x78\xda'))]
for k in range(N):
    y0,y1=lim[k],lim[k+1];bl=bytes(px[y0*ln:y1*ln]);c=zlib.compressobj(9,zlib.DEFLATED,-15,9,zlib.Z_FILTERED);z=c.compress(bl)+c.flush(zlib.Z_FULL_FLUSH)
    hd=struct.pack('>IIBBBBB',W,y1-y0,8,2,0,0,0);deb=sig+ch(b'IHDR',hd);p='fichiers/bande-%d.png'%(k+1)
    open(D+'/'+p,'wb').write(deb+ch(b'IDAT',b'\x78\xda'+z+b'\x03\x00'+struct.pack('>I',zlib.adler32(bl)))+ch(b'IEND',b''))
    rec+=[b6(struct.pack('>I4s',len(z),b'IDAT')),[p,len(deb)+10,len(z)],b6(struct.pack('>I',zlib.crc32(b'IDAT'+z)))]
rec+=[b6(ch(b'IDAT',b'\x03\x00'+struct.pack('>I',zlib.adler32(bytes(px))))+ch(b'IEND',b''))];f[0].append(rec);del px,raw
# PDF : meme image JPG, enveloppe PDF autour
jp=open('site/'+F+'_HD.jpg','rb').read();pd=open('site/'+F+'_impression.pdf','rb').read();i=pd.find(jp[:4000]);n=len(jp)
if i<0 or pd[i:i+n]!=jp:   # profil couleur deplace par le convertisseur : on cherche le bloc image tel quel
    i=pd.find(b'\xff\xd8\xff');n=pd.rfind(b'\xff\xd9',i)+2-i
if pd[i:i+n]==jp:f[3].append([b6(pd[:i]),[F+'_HD.jpg',0,n],b6(pd[i+n:])]);print('PDF compose')
else:print('PDF direct');shutil.copy('site/'+F+'_impression.pdf',D+'/fichiers')
total=sum(len(base64.b64decode(x)) if isinstance(x,str) else x[2] for x in rec);f[0][1]=re.sub(r'\d+\u00a0Mo$',f'{total/1e6:.0f}\u00a0Mo',f[0][1])
for x in f[1:3]:shutil.copy('site/'+x[2],D+'/fichiers')
# controle : la recette redonne exactement les pixels
import io
out=b''.join(base64.b64decode(x) if isinstance(x,str) else open(D+'/'+x[0],'rb').read()[x[1]:x[1]+x[2]] for x in rec)
print('PNG recolle identique :',np.array_equal(np.asarray(Image.open(io.BytesIO(out)).convert('RGB')),A),len(out)/1e6);open('/tmp/recolle.png','wb').write(out);del out
h=re.sub(r',T=1024,',f',T={T},',h);h=re.sub(r'LV=\[\[.*?\]\]','LV='+json.dumps(lv),h);h=re.sub(r'FICHIERS=\[\[.*?\]\],P=',lambda m:'FICHIERS='+json.dumps(f,ensure_ascii=False)+',P=',h).replace('.jpg?${VER}','.jpg').replace("'3d.jpg?'+VER","'3d.jpg'").replace("'relief.png?'+VER","'relief.png'").replace("'3d-hd.jpg?'+VER","'3d-hd.jpg'")
open(D+'/index.html','w',encoding='utf8').write(h)
for a in('3d.jpg','3d-hd.jpg','relief.png'):shutil.copy('site/'+a,D)
shutil.copytree('site/lib',D+'/lib')
# site GitHub : pas de fichier au-dela de 100 Mo, on y sert alors les memes bandes
import glob
for x in glob.glob('site/fichiers/bande-*'):os.remove(x)
if os.path.getsize('site/'+F+'_original.png')>95e6:
    g=open('site/index.html',encoding='utf8').read();fs=json.loads(re.search(r'FICHIERS=(\[\[.*?\]\]),P=',g)[1]);fs[0]=f[0]
    g=re.sub(r'FICHIERS=\[\[.*?\]\],P=',lambda m:'FICHIERS='+json.dumps(fs,ensure_ascii=False)+',P=',g);open('site/index.html','w',encoding='utf8').write(g)
    for x in glob.glob(D+'/fichiers/bande-*'):shutil.copy(x,'site/fichiers')
    print('site : PNG servi en bandes')
