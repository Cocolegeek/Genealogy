# 5) site : pyramide de tuiles + page de visionnage
import json,os,shutil,sys
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
im=Image.open('final.png').convert('RGB');W,H=im.size;T=1024;D='site/t';shutil.rmtree(D,ignore_errors=True);os.makedirs(D)
lv=[];s=1
while True:
    w,h=round(W/s),round(H/s);lv.append((w,h))
    if max(w,h)<=T:break
    s*=2
lv=lv[::-1];n=0
for l,(w,h) in enumerate(lv):
    j=im if (w,h)==(W,H) else im.resize((w,h),Image.LANCZOS)
    for y in range(0,h,T):
        for x in range(0,w,T):
            j.crop((x,y,min(w,x+T),min(h,y+T))).save(f'{D}/{l}-{x//T}-{y//T}.jpg',quality=95,subsampling=0);n+=1
U=5/3/.33
P=[]
def add(nom,pre,n,d,bx,by,dx=None,dy=None):
    x0,x1=bx;y0,y1=by
    if dx:x0,x1=min(x0,dx[0]),max(x1,dx[1]);y1=dy[1]
    P.append([nom,pre,n,d]+[round(x0*U)-30,round(y0*U),round((x1-x0)*U),round((y1-y0)*U)])
g5="""||;||;BLOT|Jacques||;DOUBLET|Angélique||;ALLART|Jean Baptiste|15/10/1792|;EVRARD|Adélaïde|3/3/1789|28/7/1832;LAMPIN|Dominique|14/6/1787|;LEFEBVRE|Augustine|8/8/1781|31/8/1827;WIETZEL|Jean||9/2/1820;WETZEL|Catherine||;HATTERER|Ignace|1/2/1765|25/2/1833;RIETSCH|Marie Sophie|1/11/1779|20/11/1810;GUELLE|Jacques||22/1/1831;DUPERREY|Suzanne||;PIQUENARD|Jean|17/8/1748|;LECOQ|M. Françoise|23/8/1768|;DUPERRON|Melchior|4/2/1766|11/7/1823;LAUDREL|M. Agathe|27/1/1778|8/5/1838;MESNIER|Louis|4/9/1750|17/6/1827;HÉBERT|Marie|23/2/1764|17/10/1808;MOUSSEAUX|Pierre|26/9/1758|20/10/1818;ROYER|M. Louise|25/1/1756|9/2/1821;GAUVIN|Toussaint|21/10/1744|4/5/1812;LALOYEAU|M. Geneviève||8/3/1809;VIGREUX|Jean Pierre|23/7/1778|3/2/1864;AUBIN|Catherine|10/5/1782|6/8/1869;TIREL|Pierre|10/12/1787|1837;AMAURY|Françoise|25/7/1792|;CAMPIGNY|Louis|22/7/1797|;JULIENNE|M. Catherine|28/4/1797|;DAILLY|François|21/8/1791|10/3/1854;GATELEAU|Colette|19/1/1783|15/10/1852"""
for i,r in enumerate(g5.split(';')):
    c=r.split('|')
    if c[0]:
        x=(91+58.9*i) if i<16 else 1040+58.7*(i-16);add(*c,(x,x+59),(157,284))
g4="""||;BLOT|Louise Pélagie|15/5/1800|;ALLART|Louis Joseph|15/4/1814|;LAMPIN|Félicité||;WIETZEL|Jacques|22/1/1792|17/9/1866;HATTERER|Anne Marie|10/12/1799|28/3/1834;GUELLE|Julien|15/5/1803|;PIQUENARD|Marie|29/9/1799|;DUPERRON|Antoine|2/6/1803|11/11/1880;MESNIER|Julie Caroline|10/3/1803|14/9/1874;MOUSSEAUX|Jean Pierre|29/7/1783|10/4/1858;GAUVIN|M. Françoise|5/7/1788|31/5/1855;VIGREUX|Casimir|1/4/1813|23/2/1895;TIREL|Sophie|5/6/1814|16/4/1884;CAMPIGNY|Victor|8/11/1818|23/3/1884;DAILLY|Angelina|29/7/1817|25/5/1903"""
nx=[(107,192),(211,298),(337,424),(441,525),(571,657),(675,758),(806,890),(913,993),(1084,1169),(1185,1268),(1317,1402),(1420,1504),(1551,1636),(1655,1738),(1784,1870),(1888,1974)]
dx=[(92,198),(200,312),(320,430),(434,542),(555,660),(663,776),(790,898),(903,1014),(1064,1174),(1178,1288),(1298,1406),(1410,1518),(1533,1642),(1646,1756),(1772,1878),(1882,1978)]
for i,r in enumerate(g4.split(';')):
    c=r.split('|')
    if c[0]:add(*c,nx[i],(330,430),dx[i],(445,508))
g3="""BLOT|Nicolas|16/8/1833|13/8/1899;ALLART|Adélaïde Augustine|14/9/1836|20/11/1874;WIETZEL|Florent|29/4/1825|14/12/1896;GUELLE|Aimée Madeleine|11/3/1834|18/1/1920;DUPERRON|Joseph Félix|14/1/1832|3/11/1896;MOUSSEAUX|Marie Françoise|21/9/1828|3/1/1907;VIGREUX|Gustave Fortuné|21/4/1839|25/8/1908;CAMPIGNY|Vitaline Colette Angelina|25/8/1851|25/9/1893"""
for r,a,b in zip(g3.split(';'),[(141,266),(370,494),(602,727),(834,957),(1114,1238),(1352,1472),(1590,1710),(1822,1944)],[(90,312),(316,535),(552,774),(778,1006),(1068,1296),(1298,1528),(1545,1764),(1768,1980)]):add(*r.split('|'),a,(560,700),b,(708,772))
g2="""BLOT|Joseph Constant Albert|4/4/1865|31/8/1935;WIETZEL|Florentine|4/2/1866|10/6/1937;DUPERRON|Louis Jules|29/9/1862|17/8/1921;VIGREUX|Angelina Sophie|17/8/1870|10/9/1943"""
for r,a,b in zip(g2.split(';'),[(255,379),(716,836),(1223,1347),(1700,1822)],[(212,437),(672,896),(1178,1402),(1640,1866)]):add(*r.split('|'),a,(795,935),b,(940,1004))
add('BLOT','André Eugène','24/2/1899','18/8/1988',(492,615),(935,1090),(443,668),(1092,1160));add('DUPERRON','Lucienne Angèle Julie','29/12/1903','26/12/1969',(1456,1578),(938,1090),(1406,1636),(1094,1162))
add('BLOT','Jacques Jules Albert','28/4/1927','',(952,1120),(994,1195),(940,1136),(1200,1272))
# place de chacun dans l'arbre : generation, rang (pere = 2r, mere = 2r+1)
GR=[(5,i) for i,r in enumerate(g5.split(';')) if r.split('|')[0]]+[(4,i) for i,r in enumerate(g4.split(';')) if r.split('|')[0]]+[(3,i) for i in range(8)]+[(2,i) for i in range(4)]+[(1,0),(1,1),(0,0)]
assert len(GR)==len(P);[p_.extend(g_) for p_,g_ in zip(P,GR)];P[-1].append('Marié le 19/3/1949 à Douala, Jacqueline CALLET')
# telechargements
import io,hashlib,img2pdf
from PIL import ImageCms
p=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes();F='site/fichiers/Arbre_genealogique_BLOT';os.makedirs('site/fichiers',exist_ok=True)
im.save(F+'_HD.jpg',quality=95,subsampling=0,dpi=(300,300),icc_profile=p)
from PIL import ImageFilter
k4=im.resize((3840,round(3840*H/W)),Image.LANCZOS).filter(ImageFilter.UnsharpMask(.7,45,2));import oxipng
k4.save(F+'_4K.jpg',quality=95,subsampling=0,dpi=(300,300),icc_profile=p)
k4.save(F+'_Ultra_4K.png',compress_level=1,dpi=(300,300),icc_profile=p);oxipng.optimize(F+'_Ultra_4K.png',level=3)
if '--sans-png' not in sys.argv:
    import oxipng;im.save(F+'_original.png',compress_level=1,dpi=(300,300),icc_profile=p);oxipng.optimize(F+'_original.png',level=2)
open(F+'_impression.pdf','wb').write(img2pdf.convert(F+'_HD.jpg',layout_fun=img2pdf.get_layout_fun((img2pdf.mm_to_pt(594),img2pdf.mm_to_pt(420)),fit=img2pdf.FitMode.into),title='Arbre généalogique de Jacques Blot'))
mo=lambda f:f"{os.path.getsize(f)/1e6:.0f} Mo";ver=hashlib.md5(open('final.png','rb').read()).hexdigest()[:8]
f=lambda n,t,x:[n,t+', '+mo(F+x),'fichiers/Arbre_genealogique_BLOT'+x]
FI=[[a_,mo(F+x_),'fichiers/Arbre_genealogique_BLOT'+x_] for a_,x_ in(('PNG 10K','_original.png'),('PNG 4K','_Ultra_4K.png'),('JPG 10K','_HD.jpg'),('PDF A2','_impression.pdf'))]
h=open('page.html',encoding='utf8').read().replace('<!--ARBRE-->',open('ref/arbre.svg.txt').read()).replace('/*DATA*/',f'const VER="{ver}",W={W},H={H},T={T},LV={json.dumps(lv)},FICHIERS={json.dumps(FI,ensure_ascii=False)},P={json.dumps(P,ensure_ascii=False)};')
open('site/index.html','w',encoding='utf8').write(h);open('site/.nojekyll','w').close()
print(n,'tuiles',round(sum(os.path.getsize(f'{D}/{f}') for f in os.listdir(D))/1e6,1),'Mo',len(P),'personnes',lv,FI)
