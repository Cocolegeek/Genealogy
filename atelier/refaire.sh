#!/bin/bash
# Reprend les photos du dossier Drive, recalcule l'image, puis le site dans site/
# Usage : ./refaire.sh   (le dossier Drive doit etre partage par lien)
set -e; cd "$(dirname "$0")"; mkdir -p t photos/ site/lib
D=${DRIVE:-1ww_elD7bY-x46N3zghuqzyy4HbQdNHCv}
curl -sSL "https://drive.google.com/embeddedfolderview?id=$D#list" -o t/liste.html
python3 - <<'P' > t/liste.txt
import re;h=open('t/liste.html',errors='ignore').read()
for a,b in zip(re.findall(r'id="entry-([\w-]+)"',h),re.findall(r'flip-entry-title">(.*?)<',h)):
    if b.lower().endswith(('.jpg','.jpeg')):print(a,b.replace(' ','_'))
P
while read -r id n; do [ -s "photos/$n" ] || { echo "nouvelle photo : $n"; curl -sSL "https://drive.google.com/uc?export=download&id=$id" -o "photos/$n"; }; done < t/liste.txt
python3 a_recale.py; python3 b_lumiere.py; python3 b2_teinte.py; python3 c_fusion.py | tail -1; python3 d_final.py; python3 g_relief.py; python3 e_site.py; python3 f_prive.py; rm -f suzy/fichiers_prive.json; python3 suzy/publie.py; python3 suzy/prive_leger.py
