import sys; sys.path.insert(0,__import__('os').environ['WS']+'/src'); from shots import *; import wild
sc=reset(2400,1005,40); sc.render.use_motion_blur=False; sc.render.film_transparent=True; hf=lambda x,y: -2.6+.35*fbm(x,y,7,4,.12)+.055*(np.abs(x)-6).clip(0)*1.0-.03*y
sky(-86,9,.075,dust=2.); sun(-86,9,5.,(1,.72,.48),.8); cols=((.05,.045,.018),(.24,.18,.07),(.52,.40,.2)); g,_=grassfield((-60,60,2,90),(-16,16,3,24),cols,h=.55,dens=(26,5.),hf=hf,seed=1,wind=.1,seedheads=.5)
rng=np.random.default_rng(14); nm=needle_mat(); bm=bark_mat('pine',(.6,.55,.5)); cs=[conifer(f'con{i}',13+3*i,i,0,nm,bm,dens=.95) for i in range(4)]
pts=[(x,y) for x,y in zip(np.r_[rng.uniform(-34,-9,38),rng.uniform(10,36,38),rng.uniform(-30,30,16)],np.r_[rng.uniform(24,60,38),rng.uniform(26,62,38),rng.uniform(62,86,16)])]; treeline(cs,pts,rng,(.45,.85),hf)
c=camera((0,0,1.),(0,40,3.3),42,None); im=sc.render.image_settings; im.color_mode='RGBA'; render('fg.exr')
