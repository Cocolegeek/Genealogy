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
f=[x for x in json.loads(re.search(r'FICHIERS=(\[\[.*?\]\])',h)[1]) if x[2].endswith('.jpg')]
h=re.sub(r',T=1024,',f',T={T},',h);h=re.sub(r'LV=\[\[.*?\]\]','LV='+json.dumps(lv),h);h=re.sub(r'FICHIERS=\[\[.*?\]\]',lambda m:'FICHIERS='+json.dumps(f,ensure_ascii=False),h).replace('.jpg?${VER}','.jpg').replace("'3d.jpg?'+VER","'3d.jpg'").replace("'relief.png?'+VER","'relief.png'")
open(D+'/index.html','w',encoding='utf8').write(h)
for a in('3d.jpg','relief.png'):shutil.copy('site/'+a,D)
shutil.copytree('site/lib',D+'/lib');os.makedirs(D+'/fichiers')
for x in f:shutil.copy('site/'+x[2],D+'/fichiers')
