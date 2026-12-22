# Arbre généalogique de Jacques Blot

Version numérique de l'arbre peint et écrit à la plume, assemblée à partir de photos. Rien n'est redessiné ni généré : chaque trait vient d'une photo.

- **Le site** est dans la branche `gh-pages`.
- **La fabrication** est dans le dossier `atelier/`.

## Ajouter des photos

1. Déposer les nouvelles photos dans le dossier Google Drive (partagé par lien).
2. Lancer `atelier/refaire.sh` : il récupère les nouvelles photos, refait l'image, les fichiers à télécharger et le site (dossier `atelier/site/`).
3. Publier le contenu de `atelier/site/` dans la branche `gh-pages`.

Python 3 avec `opencv-python numpy scipy pillow img2pdf pyoxipng`.
