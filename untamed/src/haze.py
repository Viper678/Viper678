# haze.py S in out fov az pitch camH  hazeColor(sunward) hazeColor(away) sunaz sunel density scaleheight mistdensity misttop  gain
import sys,numpy as np; sys.path.insert(0,sys.argv[1]+'/src'); from exr import *; import OpenEXR; from scipy.ndimage import gaussian_filter
S,inp,out,fov,az,pitch,cH,sunaz,sunel,dens,Hs,mist,mtop,gain=[sys.argv[1],sys.argv[2],sys.argv[3]]+[float(x) for x in sys.argv[4:15]]
c1=np.array(eval(sys.argv[15]),'f4'); c2=np.array(eval(sys.argv[16]),'f4'); c3=np.array(eval(sys.argv[17]),'f4')
a=read(inp); z=read(inp.replace('.exr','_z.exr'))[...,0]*100.; h,w=z.shape; sky=z<1; z=np.where(sky,60000,z)
f=(w/2)/np.tan(np.radians(fov/2)); X,Y=np.meshgrid(np.arange(w)-w/2+.5,-(np.arange(h)-h/2+.5)); p=np.radians(pitch); d=np.stack([X,f*np.cos(p)-Y*np.sin(p),f*np.sin(p)+Y*np.cos(p)],-1); d/=np.linalg.norm(d,axis=-1,keepdims=True)
sa=np.radians(sunaz-az); s=np.array([np.sin(sa)*np.cos(np.radians(sunel)),np.cos(sa)*np.cos(np.radians(sunel)),np.sin(np.radians(sunel))]); mu=np.clip(d@s,-1,1)
dz=d[...,2]; 
def od(den,H,base):  # optical depth of exponential layer
    k=dz/H; t=np.where(np.abs(k*z)<1e-4,z,(1-np.exp(-np.clip(k*z,-30,50)))/np.where(np.abs(k)<1e-9,1e-9,k)); return den*np.exp(-(cH-base)/H)*t
tau=od(dens*1e-5,Hs,2050.); tau=np.where(sky,0,tau); T=np.exp(-tau)[...,None]
ph=.55+1.3*np.clip(mu,0,1)**6+3.0*np.clip(mu,0,1)**60; col=c2+(c1-c2)*np.clip(.5+.5*mu,0,1)[...,None]**2; out_=a*T+(1-T)*col*ph[...,None]
def vnoise(x,y,seed):
    r=np.random.default_rng(seed); G=r.random((256,256)); xi=np.floor(x).astype(int); yi=np.floor(y).astype(int); u=x-xi; v=y-yi; u=u*u*u*(u*(u*6-15)+10); v=v*v*v*(v*(v*6-15)+10); g=lambda a,b: G[a%256,b%256]
    return (g(xi,yi)*(1-u)+g(xi+1,yi)*u)*(1-v)+(g(xi,yi+1)*(1-u)+g(xi+1,yi+1)*u)*v
def fb(x,y,seed,o=6,g=.52):
    t=0;a=1;n_=0
    for i in range(o): t=t+a*vnoise(x*2**i+i*7.3,y*2**i+i*3.1,seed+i); n_+=a; a*=g
    return t/n_
cl=float(sys.argv[18]) if len(sys.argv)>18 else 0
if cl>0:
    ccol=np.array(eval(sys.argv[19]),'f4'); cs=int(sys.argv[20]); el=np.maximum(dz,.004)+.055; cx=d[...,0]/el; cy=d[...,1]/el
    wx=fb(cx*.35,cy*.35,cs+40,4); wy=fb(cx*.35+9,cy*.35+4,cs+50,4); q_=fb(cx*.55+2.2*wx,cy*1.5+2.2*wy,cs,7,.58); big=fb(cx*.22,cy*.3,cs+20,3)
    dn=np.clip((q_*.62+big*.38-(.62-.22*cl))/.20,0,1)**1.25*.88; dn=dn*np.clip((dz-.0)/.05,0,1)*np.clip(1.15-dz*1.0,0,1); th=np.clip(q_*1.6-.35,0,1); lit=.62+.5*th+1.6*np.clip(mu,0,1)**10
    dn=dn*sky; out_=out_*(1-dn[...,None])+(ccol*lit[...,None])*dn[...,None]
if mist>0:
    rng=np.random.default_rng(5); gx_=d[...,0]*np.minimum(z,14000)/900; gy_=d[...,1]*np.minimum(z,14000)/900; n=fb(gx_*.5,gy_*.5,77,5)+.6*fb(X/210.,Y/60.,78,4); n=n-n.mean(); n=n/n.std(); q=np.linspace(0,1,w)
    top=mtop*(1+.35*n); alt=cH-2050+dz*z; layer=np.where(sky,0,1/(1+np.exp((alt-top)/(.30*mtop+10)))); m=(1-np.exp(-mist*layer*np.clip(z/6000,0,1.6)))[...,None]; out_=out_*(1-m)+c3*m
out_*=gain; hd={'compression':OpenEXR.ZIP_COMPRESSION,'type':OpenEXR.scanlineimage}; OpenEXR.File(hd,{'RGB':out_.astype('f4')}).write(out)
