# encre : isole un trait d'ecriture de l'arbre sous forme de transparence (image / papier), pour le reposer ailleurs sur du vrai papier
import cv2,numpy as np
A=cv2.imread('final.png')
def papier(c,s=28):
    """papier local sans l'encre : flou normalise des pixels clairs"""
    f=c.astype(np.float32);g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY).astype(np.float32);b=cv2.GaussianBlur(cv2.dilate(g,np.ones((25,25))),(0,0),12)
    m=((f.min(2)>.0)&(g>b-26)).astype(np.float32);m=cv2.erode(m,np.ones((5,5)));sat=f[...,2]-f[...,1];m*=(np.abs(sat-np.median(sat[m>0]))<14)
    w=cv2.GaussianBlur(m,(0,0),s)+1e-4;return np.dstack([cv2.GaussianBlur(f[...,k]*m,(0,0),s)/w for k in range(3)])
def transp(x0,y0,x1,y1,marge=60):
    X0,Y0=max(0,x0-marge),max(0,y0-marge);c=A[Y0:y1+marge,X0:x1+marge];T=c/papier(c);return T[y0-Y0:y0-Y0+y1-y0,x0-X0:x0-X0+x1-x0].astype(np.float32)
def comps(T,seuil=.72,canal=None,mini=25):
    t=T.min(2) if canal is None else T[...,canal];n,l,s,c=cv2.connectedComponentsWithStats((t<seuil).astype(np.uint8),connectivity=8);return l,[i for i in range(1,n) if s[i,4]>=mini],s
