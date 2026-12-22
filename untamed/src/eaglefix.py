"""break the mirror symmetry of the plate past its right-hand edge (visible from frame ~46)"""
import cv2,numpy as np
for f in range(44,72):
    p=f'out/eagle/{f:04d}.png'; im=cv2.imread(p).astype('f4'); s=1677-12.15*(f-67); h,w=im.shape[:2]
    if s>w: continue
    X,Y=np.meshgrid(np.arange(w,dtype='f4'),np.arange(h,dtype='f4')); d=np.clip(X-s,0,None); sm=cv2.GaussianBlur(im,(0,0),1.6); g=im-sm
    d=np.clip(X-(s-14),0,None); y2=Y-(.10*d+10*(1-np.exp(-d/60)))*np.clip((Y-610)/90,0,1); x2=np.where(d>0,(s-14)-d*.42,X)
    o=cv2.remap(sm,x2.astype('f4'),y2.astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); a=np.clip((X-(s-16))/4,0,1)[...,None]; r=im*(1-a)+(o+np.roll(np.tile(g[:200],(5,1,1))[:h],37,1))*a
    cv2.imwrite(p,r.clip(0,255).astype('u1'),[cv2.IMWRITE_PNG_COMPRESSION,2])
