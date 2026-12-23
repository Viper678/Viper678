import sys,os; sys.path.insert(0,__import__('os').environ['WS']+'/src'); from post import *; from exr import read
OUT=os.environ.get('DOUT','out/dawn'); os.makedirs(OUT,exist_ok=True); N=128; B=read('plates/dawn_nomist.exr').copy(); z=read('plates/dawn_z.exr')[...,0]*100.; h,w=z.shape; sky=z<1
k_=cv2.erode(sky.astype('u1'),np.ones((9,9))).astype('f4'); k_=cv2.GaussianBlur(k_,(0,0),2)[...,None]; m_=sky.astype('f4')[...,None]; g_=lambda a:cv2.GaussianBlur(a,(0,0),5).reshape(h,w,-1); B=B*(1-k_)+g_(B*m_)/np.maximum(g_(m_),1e-3)*k_
with OpenEXR.File('fg2.exr',separate_channels=True) as f: ch={}; [ch.update(q.channels) for q in f.parts]; FG=np.stack([np.array(ch['ViewLayer.Combined.'+c].pixels,'f4') for c in 'RGBA'],-1); MZ=np.array(ch['ViewLayer.Mist.Z'].pixels,'f4')
# ground haze between the trees: thickens with distance, thins with height in frame
fh,fw=MZ.shape; dist=2+np.clip(MZ,0,1)*140; yy_=np.linspace(0,1,fh)[:,None]; hz=1-np.exp(-np.clip(dist-14,0,None)*(.0005+.0027*np.clip((yy_-.38)/.45,0,1)**2.2)); FG[...,:3]=FG[...,:3]*(1-hz[...,None])+hz[...,None]*FG[...,3:]*np.array([.60,.515,.475],"f4")*.92
fov,az,pitch,cH=34,254,6.3,2175; fz=cv2.resize(z,(w//3,h//3),interpolation=cv2.INTER_NEAREST); fs=fz<1; hh,ww=fz.shape; f_=(ww/2)/math.tan(math.radians(fov/2)); X,Y=np.meshgrid(np.arange(ww)-ww/2+.5,-(np.arange(hh)-hh/2+.5)); p=math.radians(pitch); d=np.stack([X,f_*np.cos(p)-Y*np.sin(p),f_*np.sin(p)+Y*np.cos(p)],-1); d/=np.linalg.norm(d,axis=-1,keepdims=True); zz=np.where(fs,30000,fz)
def mist(t):
    """ray-marched valley fog bank on the real terrain (metres)"""
    T=np.ones((hh,ww),'f4'); L=np.zeros((hh,ww),'f4'); cuts=np.linspace(700,11500,26)
    for a,b in zip(cuts[:-1],cuts[1:]):
        m=(a+b)/2; P=d*m; alt=cH+P[...,2]-2060; q=np.stack([P[...,0]/900+t*.0035,P[...,1]/900,alt/330+t*.0009],-1); n=n3(q,.55)*.62+n3(q*1.+3,1.7)*.27+n3(q+7,4.3)*.11
        top=230+620*(n-.45); den=np.clip((top-alt)/110,0,1)*np.clip((n-.25)/.35,0,1)*np.clip(1.5-np.abs(m-6000)/6500,.25,1); ds=np.clip(np.minimum(zz,b)-a,0,b-a); tr=np.exp(-den*ds*.0019); lit=.55+.75*np.clip((alt+20)/150,0,1); L+=T*(1-tr)*lit; T*=tr
    return T,L
def zoom(im,s,cx,cy,interp=cv2.INTER_LINEAR,size=(1920,804)):
    H,W=im.shape[:2]; cw=W/s; chh=cw*size[1]/size[0]; x0=cx*W-cw/2; y0=cy*H-chh/2; M=np.array([[cw/size[0],0,x0+.5*cw/size[0]-.5],[0,chh/size[1],y0+.5*chh/size[1]-.5]],'f4'); return cv2.warpAffine(im,M,size,flags=interp|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
c=dict(exp=1.45,bloom=.35,con=1.30,sat=1.25,vig=.35)
for f in (range(N) if len(sys.argv)<2 else [int(x) for x in sys.argv[1].split(',')]):
    if os.path.exists(f'{OUT}/{f:04d}.png') and len(sys.argv)<2: continue
    k=f/N; T,L=mist(f*1.0); T=cv2.resize(T,(w,h),interpolation=cv2.INTER_CUBIC); L=cv2.resize(L,(w,h),interpolation=cv2.INTER_CUBIC); im=B*T[...,None]+L[...,None]*np.array([.62,.51,.46],'f4')
    bg=zoom(im,1.03+.045*k,.515+.006*k,.50); fg=zoom(FG,1.02+.13*k,.5+.010*k,.505-.012*k); a=np.clip(fg[...,3:],0,1); yy=np.linspace(0,1,804)[:,None,None]; mv=np.clip((yy-.60)/.40,0,1)*.035; col=fg[...,:3]*(1-mv)*1.25+mv*np.array([.60,.50,.46])*a
    cv2.imwrite(f'{OUT}/{f:04d}.png',grade(bg*(1-a)+col,c,f)[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2])
