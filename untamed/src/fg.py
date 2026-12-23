import sys; sys.path.insert(0,__import__('os').environ['WS']+'/src'); from shots import *; import wild
W=int(sys.argv[1]) if len(sys.argv)>1 else 2600; sc=reset(W,int(W*804/1920),int(sys.argv[2]) if len(sys.argv)>2 else 64); sc.render.use_motion_blur=False; sc.render.film_transparent=True; hf=lambda x,y: -2.6+.35*fbm(x,y,7,4,.12)+.055*(np.abs(x)-6).clip(0)*1.0-.03*y
sky(-100,10,.085,dust=2.); sun(-104,11,5.6,(1,.74,.50),.8); cols=((.05,.045,.018),(.24,.18,.07),(.52,.40,.2)); g,_=grassfield((-60,60,2,110),(-16,16,3,24),cols,h=.55,dens=(34,7.),hf=hf,seed=1,wind=.1,seedheads=.5,wd=.005)
rng=np.random.default_rng(21); nm=needle_mat((.014,.030,.013),(.050,.078,.028)); bm=bark_mat('pine',(.62,.56,.5))
# full spruce, narrow subalpine fir, lodgepole with a bare lower stem, young fir, thin old survivor
K=dict(spruce=[conifer(f'sp{i}',17+3*i,i,0,nm,bm,dens=1.5,br=2.1,irr=.45,width=.185,crown=.03,sag=.16,nw=.010) for i in range(3)],fir=[conifer(f'fi{i}',13+2*i,10+i,0,nm,bm,dens=1.6,br=2.6,irr=.30,width=.115,crown=.02,sag=.20,nw=.010) for i in range(3)],pine=[conifer(f'pi{i}',19+2*i,20+i,0,nm,bm,dens=1.3,br=1.6,irr=.7,width=.105,crown=.40,sag=.02,dead=.15,nw=.010) for i in range(2)],young=[conifer(f'yo{i}',4+1.5*i,30+i,0,nm,bm,dens=1.5,br=1.9,irr=.35,width=.24,crown=.01,sag=.12,nw=.009) for i in range(2)])
def put(k,x,y,s): c=K[k][rng.integers(len(K[k]))]; inst(c,(x,y,float(hf(np.array(x),np.array(y)))-.1),(rng.normal(0,.018),rng.normal(0,.018),rng.random()*6.28),s)
def grove(cx,cy,n,sx,sy,mix,sc_=(.55,1.)):
    P=[]
    for _ in range(4000):
        if len(P)>=n: break
        x,y=rng.normal(cx,sx),rng.normal(cy,sy)
        if y>13 and all((x-a)**2+(y-b)**2>2.0 for a,b in P): P.append((x,y)); u=rng.random(); k='spruce' if u<mix[0] else 'fir' if u<mix[1] else 'pine' if u<mix[2] else 'young'; put(k,x,y,rng.uniform(*sc_))
grove(-15,27,13,3.6,5,(.5,.8,.95)); grove(-25,45,20,6,9,(.4,.75,.95)); grove(17,30,12,3.2,5,(.5,.85,.95)); grove(29,48,22,6,9,(.4,.75,.95)); grove(-8.5,48,7,2.0,5,(.3,.8,.85),(.4,.7)); grove(12,62,9,3,6,(.3,.8,.9),(.4,.75)); grove(1.5,78,12,9,6,(.3,.75,.8),(.30,.55)); grove(-6.5,36,2,1.2,2,(0,.9,.9),(.28,.42)); grove(9,34,2,1.2,2,(0,.9,.9),(.28,.45))
for i in range(60): x=rng.uniform(-70,70); y=rng.uniform(80,115); (abs(x-2)>13) and put(['spruce','fir'][i%2],x,y,rng.uniform(.6,1.))
ms=wild.SC.world.mist_settings; ms.start,ms.depth=2,140; ms.falloff='LINEAR'; wild.SC.view_layers[0].use_pass_mist=True
c=camera((0,0,1.),(0,40,3.3),42,None); im=sc.render.image_settings
try: im.media_type='MULTI_LAYER_IMAGE'
except Exception: pass
im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'; render('fg2.exr')
