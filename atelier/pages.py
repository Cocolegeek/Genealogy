# 7) regenere seulement les deux index.html (site et prive) a partir de page.html, avec les donnees deja calculees
import re,json,os
sz=json.load(open('suzy/donnees.json',encoding='utf8')) if os.path.exists('suzy/donnees.json') else None;arbre=open('ref/arbre.svg.txt').read();rx=re.compile(r'const VER=".*?\]\];',re.S)
for d in('site','prive'):
    f=d+'/index.html';data=rx.search(open(f,encoding='utf8').read())[0];h=open('page.html',encoding='utf8').read().replace('<!--ARBRE-->',arbre).replace('/*DATA*/',data)
    if sz:h=h.replace('/*SUZY*/null',json.dumps({**sz,'v':sz['v'] if d=='site' else '','F':json.load(open('suzy/fichiers_prive.json',encoding='utf8')) if d=='prive' and os.path.exists('suzy/fichiers_prive.json') else sz['F']},ensure_ascii=False))
    if d=='prive':
        for a,b in(('.jpg?${VER}`','.jpg`'),("'3d.jpg?'+VER","'3d.jpg'"),("'relief.png?'+VER","'relief.png'"),("'3d-hd.jpg?'+VER","'3d-hd.jpg'")):assert h.count(a)==1,a;h=h.replace(a,b)
    open(f,'w',encoding='utf8').write(h);print(f,len(h))
