import sys,os,json,math,numpy as np,cv2,OpenEXR,warnings; warnings.filterwarnings('ignore')
from scipy.ndimage import map_coordinates,gaussian_filter
S=__import__('os').environ['WS']+''; cv2.setNumThreads(4)
W0,H0=1920,804
_v=None
def vol():
    global _v
    if _v is None:
        p=S+'/work/vol.npy'
        if os.path.exists(p): _v=np.load(p)
        else:
            r=np.random.default_rng(2); n=96; t=0
            for s_,a in((9,1.),(4.5,.55),(2.2,.3),(1.1,.16)): x=gaussian_filter(r.standard_normal((n,)*3),s_,mode='wrap'); t=t+a*x/x.std()
            t=(t-t.mean())/t.std(); _v=np.clip(.5+.28*t,0,1).astype('f4'); np.save(p,_v)
    return _v
def n3(P,f): q=(P*f*96/8.)%96; return map_coordinates(vol(),[q[...,0].ravel(),q[...,1].ravel(),q[...,2].ravel()],order=1,mode='grid-wrap',prefilter=False).reshape(P.shape[:-1])
def load(path):
    with OpenEXR.File(path,separate_channels=True) as f:
        c={}; [c.update(p.channels) for p in f.parts]
        g=lambda n:np.array(c[n].pixels,'f4'); return np.stack([g('ViewLayer.Combined.'+k) for k in 'RGB'],-1),g('ViewLayer.Mist.Z')
def tmq(a): x=np.clip(a.mean(-1)*1.2,0,None); return (np.clip(x/(1+x),0,1)**.6*255).astype('u1')
_dis=None
def flow(a,b):
    global _dis
    if _dis is None: _dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); _dis.setFinestScale(1); _dis.setVariationalRefinementIterations(5)
    return _dis.calc(tmq(a),tmq(b),None)
def warp(im,fl):
    h,w=fl.shape[:2]; X,Y=np.meshgrid(np.arange(w,dtype='f4'),np.arange(h,dtype='f4')); return cv2.remap(im,X+fl[...,0],Y+fl[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def interp(a,b,ma,mb):
    f01,f10=flow(a,b),flow(b,a); t0=-.25*f01+.25*f10; t1=.25*f01-.25*f10; A,B=warp(a,t0),warp(b,t1); d=np.abs(np.log1p(A)-np.log1p(B)).mean(-1); c0=np.linalg.norm(f01+warp(f10,f01),axis=-1); c1=np.linalg.norm(f10+warp(f01,f10),axis=-1); wa=1/(1+warp(c0,t0)); wb=1/(1+warp(c1,t1)); w=(wa/(wa+wb))[...,None]; return A*w+B*(1-w),warp(ma,t0)*w[...,0]+warp(mb,t1)*(1-w[...,0])
def tnr(cur,nb,sig=.10):
    acc=cur.copy(); ws=np.ones(cur.shape[:2]+(1,),'f4'); lc=np.log1p(np.clip(cur,0,20))
    for n in nb: 
        w_=warp(n,flow(cur,n)); d=cv2.GaussianBlur(np.abs(np.log1p(np.clip(w_,0,20))-lc).mean(-1),(0,0),1.5); k=np.exp(-(d/sig)**2)[...,None]*.8; acc+=w_*k; ws+=k
    return acc/ws
def sundir(az,el): a,e=math.radians(az),math.radians(el); return np.array([math.sin(a)*math.cos(e),math.cos(a)*math.cos(e),math.sin(e)])
def hg(mu,g): return (1-g*g)/(1+g*g-2*g*mu)**1.5
def fog(img,mist,meta,c,t):
    """froxel participating media"""
    mist=cv2.GaussianBlur(cv2.medianBlur(mist.astype('f4'),5),(0,0),.8); h,w=mist.shape; nx,ny,nz=176,74,64; M=np.array(meta['M']); s0,dd=meta['mist']; dist=s0+mist*dd; far=c.get('far',90.); tanx=18./meta['lens']; tany=tanx*h/w
    xs=(np.arange(nx)+.5)/nx*2-1; ys=1-(np.arange(ny)+.5)/ny*2; X,Y=np.meshgrid(xs,ys); D=np.stack([X*tanx,Y*tany,-np.ones_like(X)],-1); D/=np.linalg.norm(D,axis=-1,keepdims=True); D=D@M[:3,:3].T; o=M[:3,3]
    zs=far*(np.linspace(0,1,nz+1)**1.9); zs[0]=.3; zm=(zs[1:]+zs[:-1])/2; dz=np.diff(zs); P=o+D[:,:,None,:]*zm[None,None,:,None]; wind=np.array(c.get('wind',(.35,.05,.02)))*t/24
    hgt=P[...,2]-c.get('z0',0.); n=n3(P-wind,c.get('nf',.35)); n2=n3(P*1.0-wind*1.7+5,c.get('nf',.35)*3.1); nn=np.clip((n*.7+n2*.3-.30)/.40,0,1); rho=c.get('rho',.01)*np.exp(-np.clip(hgt,-1,None)/c.get('H',1.2))*(c.get('nb',.25)+(1-c.get('nb',.25))*2*nn)+c.get('air',.0004)
    if meta.get('extra',{}).get('puffs') and c.get('dust',0):
        du=np.zeros_like(rho); 
        for x,y,z,age in meta['extra']['puffs']:
            r=c.get('pr',.45)+.030*age**.95; am=c['dust']*min(1,(age+1)/5.)*math.exp(-age/c.get('plife',26.))/r**.7; cz=z+.12+.013*age; q=((P[...,0]-x+.012*age)**2+(P[...,1]-y)**2)/r**2+((P[...,2]-cz)/(r*.75))**2; m=q<7; du[m]+=am*np.exp(-q[m])
        nd=np.clip((n3(P-wind*2,.9)*.6+n3(P-wind*3+2,2.6)*.4-.30)/.38,0,1); rho=rho+du*(.15+1.7*nd)
    L=sundir(*c['sun']); mu=(D@L)[...,None]; ph=.35*hg(mu,c.get('g',.72))+.25; light=np.array(c['sunc'])[None,None,None]*ph[...,None]+np.array(c['amb'])
    if c.get('rays'):
        u=np.cross(L,[0,0,1.]); u/=np.linalg.norm(u); v=np.cross(L,u); q=np.stack([P@u,P@v,np.zeros(P.shape[:-1])+t*.002],-1); r_=np.clip((n3(q,c['rays'])-.42)/.16,0,1); light=light*(.25+1.5*r_[...,None])
    tau=rho*dz; T=np.exp(-np.cumsum(tau,-1)); Tp=np.concatenate([np.ones_like(T[...,:1]),T[...,:-1]],-1); Ls=np.cumsum(light*((Tp-T)[...,None]),2)
    # sample at pixel depth
    zi=np.interp(np.clip(dist,zs[0],far),zs[1:],np.arange(nz)); X2,Y2=np.meshgrid((np.arange(w)+.5)/w*nx-.5,(np.arange(h)+.5)/h*ny-.5); jit=(np.random.default_rng(int(t*2)).random((h,w))-.5)*.9; co=[np.clip(Y2,0,ny-1),np.clip(X2,0,nx-1),np.clip(zi+jit*.10,0,nz-1)]
    s=lambda A:map_coordinates(A.astype('f4'),co,order=1,mode='nearest',prefilter=False); Tm=s(T)[...,None]; Lm=np.stack([s(Ls[...,k]) for k in range(3)],-1); return img*Tm+Lm
def agx(x):
    # filmic curve w/ hue-preserving desat, contrasty
    m=np.array([[.842,.0784,.0792],[.0423,.8786,.0792],[.0424,.0784,.8791]]).T; x=np.clip(x,1e-9,None)@m; x=np.clip((np.log2(x)+12.47)/(4.026+12.47),0,1); x2=x*x; x4=x2*x2; y=15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+.4298*x2+.1191*x-.00232; mi=np.linalg.inv(m); return np.clip(y@mi,0,1)
def grade(img,c,f,breath=None):
    h,w=img.shape[:2]; img=img*c.get('exp',1.); img=np.nan_to_num(img)
    img=cv2.resize(img,(W0,H0),interpolation=cv2.INTER_CUBIC) if w!=W0 else img; img=np.clip(img,0,60)
    hi=np.clip(img-c.get('bt',1.1),0,8); b=0
    sm=cv2.resize(hi,(W0//4,H0//4),interpolation=cv2.INTER_AREA)
    for s_,a in((2,.30),(7,.25),(22,.25),(60,.30)): b=b+a*cv2.GaussianBlur(sm,(0,0),s_)
    b=cv2.resize(b,(W0,H0),interpolation=cv2.INTER_LINEAR); img=img+b*c.get('bloom',.35)*np.array(c.get('btint',(1.,.86,.70)))
    v=cv2.resize(cv2.GaussianBlur(cv2.resize(np.clip(img,0,3),(240,100)),(0,0),24),(W0,H0)); img=img*(1-c.get('veil',.025))+v*c.get('veil',.025)
    x=agx(img*1.0); l=(x@np.array([.2126,.7152,.0722]))[...,None]; x=np.clip(l+(x-l)*c.get('sat',1.22),0,1)
    sh=np.array(c.get('shadow',(-.012,.0,.020))); hh=np.array(c.get('high',(.030,.006,-.035))); x=x+sh*(1-l)**2+hh*l**1.2; k=c.get('con',1.34); p=c.get('piv',.40); x=np.clip(x,0,1); x=np.where(x<p,p*(x/p)**k,1-(1-p)*((1-x)/(1-p))**k)
    x=x+c.get('sharp',.45)*(x-cv2.GaussianBlur(x,(0,0),1.3)); X,Y=np.meshgrid(np.linspace(-1,1,W0),np.linspace(-1,1,H0)); r2=X**2*.8+Y**2*.45; x=x*(1-c.get('vig',.30)*r2**1.3)[...,None]
    rng=np.random.default_rng(f*7+3); g=rng.standard_normal((H0,W0)).astype('f4'); g=cv2.GaussianBlur(g,(0,0),.75); g=g/g.std(); lum=x.mean(-1); x=x+(g*(.0075*(.35+1.3*np.sqrt(np.clip(lum,0,1))*(1-np.clip(lum,0,1)))))[...,None]
    return (np.clip(x,0,1)*255+rng.random((H0,W0,1))).clip(0,255).astype('u1')
C=dict(
 elk=dict(sun=(-60,11),sunc=(1.5,1.02,.62),amb=(.10,.13,.17),rho=.012,H=1.0,nb=.10,nf=.16,far=150,exp=1.22,air=.0004,con=1.58,piv=.44,sharp=.9,sat=1.12),
 wolf=dict(sun=(118,17),sunc=(1.0,.78,.60),amb=(.13,.18,.26),rho=.006,H=.9,nf=.3,far=80,exp=1.15,dust=.35,pr=.22,plife=14,air=.0010,con=1.5,piv=.50,sharp=.9,sat=1.12,high=(.02,.008,-.015),shadow=(-.02,0,.03),tnr=0),
 bison=dict(sun=(-30,14),sunc=(2.1,1.27,.66),amb=(.16,.11,.07),rho=.0025,H=1.6,nf=.22,far=110,exp=.95,dust=.045,pr=.75,plife=34,air=.0002,sat=1.14,btint=(1,.8,.55),con=1.52,piv=.48,sharp=1.0,tnr=0),
 eagle=dict(sun=(-105,22),sunc=(.4,.36,.3),amb=(.05,.06,.08),rho=0,air=0,far=20,exp=1.05,con=1.42,tnr=.04),
 bear=dict(sun=(60,15),sunc=(1.7,1.25,.82),amb=(.10,.13,.15),rho=.009,H=.6,nb=.05,nf=.28,far=70,exp=1.42,air=.0005,rays=.10,con=1.45,piv=.43,sharp=.85,sat=1.12),
 bearhead=dict(sun=(-86,14),sunc=(1.0,.7,.4),amb=(.07,.08,.09),rho=.008,far=70,exp=1.5,air=.0009,con=1.42,sharp=.8),
 horses=dict(sun=(104,13),sunc=(1.1,.80,.55),amb=(.14,.12,.11),rho=.003,H=1.4,nf=.22,far=110,exp=1.45,dust=.030,pr=.6,plife=32,air=.0004,sat=1.10,high=(.018,.005,-.02),btint=(1,.8,.55),con=1.48,piv=.42,sharp=.85,tnr=0),
 deer=dict(sun=(116,21),sunc=(1.4,1.05,.68),amb=(.08,.11,.11),rho=.0045,H=1.4,nb=.1,nf=.2,far=80,exp=1.25,rays=.085,air=.0008,con=1.55,piv=.45,sat=1.18,sharp=.85,tnr=0),
 wolfeye=dict(sun=(-118,17),sunc=(.6,.5,.45),amb=(.12,.15,.2),rho=.005,far=40,exp=1.42,air=.0012,con=1.5,piv=.42,sharp=.8,high=(.015,.006,-.01),shadow=(-.02,0,.03)),
 elkhead=dict(sun=(-55,11),sunc=(1.4,.95,.58),amb=(.08,.1,.13),rho=.010,H=2.,far=110,exp=1.75,air=.0012,con=1.5,piv=.47,sharp=.8,tnr=.035,sat=1.3),
 howl=dict(sun=(0,6),sunc=(.9,.32,.10),amb=(.04,.02,.02),rho=.0022,H=.9,z0=1.,far=40,exp=.55,bloom=.22,btint=(1,.70,.45),sat=1.22,con=1.62,piv=.46),
)
def bgsoft(img,m,c):
    """smooth the defocused backdrop only (depth-masked, so subjects stay untouched)"""
    k=c.get('bgs',1.7)
    if not k: return img
    k=k*img.shape[1]/1280; w=(cv2.erode((m>.965).astype('f4'),np.ones((3,3),'u1')))[...,None]; b=cv2.GaussianBlur(img*w,(0,0),k)/np.maximum(cv2.GaussianBlur(w[...,0],(0,0),k),1e-3)[...,None]; wb=cv2.GaussianBlur(cv2.erode(w[...,0],np.ones((5,5),'u1')),(0,0),1.6)[...,None]*w; return img*(1-wb)+b*wb
def despeck(a,m,c):
    """soften under-sampled, defocused far foliage: high local depth variance beyond the subject"""
    m=m.astype('f4'); mu=cv2.blur(m,(5,5)); sd=np.sqrt(np.clip(cv2.blur(m*m,(5,5))-mu*mu,0,None)); lo=cv2.erode(m,np.ones((5,5))); far=c.get('dsp',.25); k=np.clip(sd/.02,0,1)*np.clip((lo-far)/.05,0,1); k=cv2.GaussianBlur(cv2.dilate(k,np.ones((3,3))),(0,0),1.2)[...,None]
    return a*(1-k)+cv2.GaussianBlur(a,(0,0),c.get('dss',1.5)*a.shape[1]/1152)*k
def process(shot,src,out,step,frames=None,scale=1.):
    os.makedirs(out,exist_ok=True); av=sorted(int(p.split('_')[-1][:-4]) for p in os.listdir(src) if p.startswith(shot+'_') and p.endswith('.exr') and 'tmp' not in p); c=C[shot]; cache={}
    def L(f):
        if f not in cache: 
            cache[f]=load(f'{src}/{shot}_{f:04d}.exr'); 
            for k in [k for k in cache if k<f-3*step]: del cache[k]
        return cache[f]
    for f in (frames or range(av[0],av[-1]+1)):
        o=f'{out}/{f:04d}.png'
        if os.path.exists(o): continue
        if f in av:
            a,m=L(f); nb=[L(k)[0] for k in(f-step,f+step) if k in av]; a=tnr(a,nb,c.get('tnr',.10)) if nb and c.get('tnr',.10)>0 else a; meta=json.load(open(f'{src}/{shot}_{f:04d}.json'))
        else:
            lo=max(x for x in av if x<f); hi=min(x for x in av if x>f); (a,ma),(b,mb)=L(lo),L(hi); a,m=interp(a,b,ma,mb); meta=json.load(open(f'{src}/{shot}_{lo:04d}.json')); m2=json.load(open(f'{src}/{shot}_{hi:04d}.json')); meta['M']=((np.array(meta['M'])+np.array(m2['M']))/2).tolist()
            for p in meta.get('extra',{}).get('puffs',[]): p[3]+=1
        if c.get('dsp',.25)<1: a=despeck(a,m,c); a=bgsoft(a,m,c)
        a=fog(a,m,meta,c,f); cv2.imwrite(o,grade(a,c,f)[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2])
if __name__=='__main__': process(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),[int(x) for x in sys.argv[5].split(',')] if len(sys.argv)>5 else None)
