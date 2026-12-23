import sys,time,json; sys.path.insert(0,__import__('os').environ['WS']+'/src'); from wild import *; import wild
P_=S+'/work/plates/'
def keyT(o,la,lb,f,ra=None,rb=None):
    """positions at shutter open/close -> linear keys f-1,f+1"""
    la,lb=np.array(la,float),np.array(lb,float); o.animation_data_clear(); m=(la+lb)/2; d=(lb-la)*2
    for s_ in(-1,1):
        o.location=m+s_*d; o.keyframe_insert('location',frame=f+s_)
        if ra is not None: a,b=np.array(ra),np.array(rb); o.rotation_euler=(a+b)/2+s_*(b-a)*2; o.keyframe_insert('rotation_euler',frame=f+s_)
def keycam(o,fn,f):
    """fn(t)->(loc,target,focus)"""
    r=[]
    for t in(f-.25,f+.25): l,tg,fo=fn(t); aim(o,l,tg); r.append((np.array(l),np.array(o.rotation_euler)))
    keyT(o,r[0][0],r[1][0],f,r[0][1],r[1][1]); o.data.dof.focus_distance=fn(f)[2]
def hand(t,amp=1.,seed=0): # handheld drift
    return amp*np.array([math.sin(t*.043+seed)+.5*math.sin(t*.101+seed*2),0,.8*math.sin(t*.057+seed*3)+.4*math.sin(t*.127+1)])
def rotz(P,a,c=(0,0)): ca,sa=math.cos(a),math.sin(a); x=P[:,0]-c[0]; y=P[:,1]-c[1]; Q=P.copy(); Q[:,0]=ca*x-sa*y+c[0]; Q[:,1]=sa*x+ca*y+c[1]; return Q
def gait(A,name):
    """native forward advance per cycle, from planted feet"""
    n=len(A); v=[]
    for i in range(n):
        a,b=A[i],A[(i+1)%n]; zmin=min(X[:494,2].min() for X in A); low=(a[:494,2]<zmin+.03*np.ptp(a[:494,2]))&(b[:494,2]<zmin+.03*np.ptp(a[:494,2]))
        if low.sum()>2: v.append(np.median(b[:494][low,1]-a[:494][low,1]))
    return abs(np.median(v))*n if v else np.ptp(A[0][:,1])*2.2
def herd_phase(name): pass
def grassfield(ext,near,cols,h=.55,dens=(90,28),trans=.5,seedheads=.3,wind=.13,hf=None,gm=None,n=260,seed=0,wd=.006,mask=None,ws=1.,rough=.45):
    """ext=(x0,x1,y0,y1); near=(x0,x1,y0,y1) denser zone"""
    rng=np.random.default_rng(seed); m=grass_mat(*cols,trans=trans,rough=rough); c=coll('clumps')
    for i in range(7): link(bpy.data.objects.new(f'c{i}',blade_mesh(f'c{i}',34,h,wd,.13,rng,bend=.75,m=m,seedheads=seedheads if i%2 else 0)),c)
    c2=coll('clumps_far')
    for i in range(5): link(bpy.data.objects.new(f'd{i}',blade_mesh(f'd{i}',60,h,wd*2.0,.36,rng,bend=.7,segs=3,m=m,seedheads=seedheads*.6)),c2)
    g=ground(*ext,n,hf,gm or dirt_mat(),name='ground'); s=[]
    gn=ground(*near,n,hf,gm,name='gnear',masks=mask); gn.hide_render=True; o=scatter(gn,c,dens[0],(.55,1.25),wind,ws,seed,mask=list(mask)[0] if mask else None); s.append(o)
    gf=ground(*ext,n,hf,gm,name='gfar'); 
    def fm(X,Y): return ((X<near[0])|(X>near[1])|(Y<near[2])|(Y>near[3])).astype(float)
    attr(gf.data,'far','FLOAT','POINT',fm(np.array([v.co.x for v in gf.data.vertices]),np.array([v.co.y for v in gf.data.vertices]))); gf.hide_render=True; o=scatter(gf,c2,dens[1],(.6,1.3),wind,ws,seed+9,mask='far'); s.append(o); return g,s
def treeline(cs,pts,rng,sc=(.7,1.3),hf=lambda x,y:0):
    for x,y in pts: inst(cs[rng.integers(len(cs))],(x,y,float(hf(np.array(x),np.array(y)))-.1),(rng.normal(0,.02),rng.normal(0,.02),rng.random()*6.28),rng.uniform(*sc))
SH={}
def shot(f): SH[f.__name__]=f; return f
# world convention: camera looks roughly +Y; plate centred on +Y
@shot
def elk():
    """bull elk walking through misty gold meadow, Tetons behind"""
    hf=lambda x,y: .10*fbm(x,y,3,3,.35)+.012*np.clip(y-6,0,None)*0
    sun_az=114; sky(sun_az,11,.085,dust=2.0); sun(sun_az,17,6.8,(1,.79,.57),.8)
    plate_card(P_+'dawn_h.exr',900,34,0,.95,(0,0,1.5),pitch=5.4,zoff=-14)
    cols=((.05,.045,.018),(.30,.215,.085),(.62,.46,.22))
    g,_=grassfield((-60,60,-2,150),(-8,8,-1,17),cols,h=.50,dens=(38,2.6),hf=hf,seed=1,wind=.10,seedheads=.45)
    rng=np.random.default_rng(4); nm=needle_mat(); bm=bark_mat('pine',(.6,.55,.5)); cs=[conifer(f'con{i}',15+3*i,i,0,nm,bm,dens=.75) for i in range(3)]
    pts=[(x+rng.normal(0,2),y) for x,y in zip(np.r_[rng.uniform(-75,-14,34),rng.uniform(17,80,32),rng.uniform(-30,40,16)],np.r_[rng.uniform(62,125,34),rng.uniform(58,120,32),rng.uniform(125,148,16)])]; treeline(cs,pts,rng,(.6,1.15),hf)
    a=Animal('elk',None,strands=520000,rad=1.,seg=5,sub=3); adv=walk_advance(a.rig,.60)*a.sc; T=38.; bg=[]
    c2=coll('cow'); b=Animal('elk',None,strands=150000,rad=1.,seg=4,coll_=c2,seed=5); b.ob.data.materials[1]=b.ob.data.materials[0]
    cow=b.rest.copy(); cow[494:]=cow[494:].mean(0)*0+cow[np.argmin(cow[:494,1])] # hide antlers inside head
    es=[inst(c2,(x,y,float(hf(np.array(x),np.array(y)))),(0,0,r),s) for x,y,r,s in((-7.5,31,-1.2,.92),(-3.5,36,1.75,.86),(8,41,-1.9,.9),(12.5,37,-1.5,.9),(4.5,47,1.4,.85))]
    cam=camera((0,0,1.),(0,9,1.),62,2.4,9.)
    # elk walks toward screen-left->right (+x); native faces -y => rotate +90deg => faces +x
    def P(t):
        ph=t/T; p=walk(a.rest,a.rig,ph%1,.60,.11,neck=.30+.05*math.sin(t*.05),yaw=-.18-.22*sm(np.array(t),40,95)); p=rotz(p,math.radians(90-8)); x=-2.55+adv*ph; y=10.2-.10*x
        p[:,0]+=x/a.sc; p[:,1]+=y/a.sc; p[:,2]+=(float(hf(np.array(x+.2),np.array(y)))-.02)/a.sc; return p,x
    def up(f):
        a.frame=a.time=f; a.pose(P(f-.25)[0],P(f+.25)[0]); q=bend_neck(b.rest,-.75+.05*math.sin(f*.04),.1*math.sin(f*.03),b.rest); q[494:]=q[np.argmin(q[:494,1])]
        if up.first: b.pose(q,q)
        up.first=False
        def cf(t): x=P(t)[1]; h=hand(t,.012); return (np.array([-1.0+.010*t,.0+.004*t,1.02])+h,np.array([-1.0+.0135*t+.3,10,1.32])+h*1.5,10.0-.0)
        keycam(cam,cf,f)
    up.first=True; return up,104,dict(sh=.35,mist=(2,170))
def runner(a,A,speed,T,x0,y0,head,hf=None,z=0.,phase0=0.):
    """galloping placement: returns P(t)->(cage verts native, world xyz). head=direction angle (0 = +x)"""
    ca,sa=math.cos(head),math.sin(head)
    def P(t):
        p=cyc(A,phase0+t/T); p=rotz(p,math.radians(90)+head); d=speed*t; x=x0+ca*d; y=y0+sa*d; h=(float(hf(np.array(x),np.array(y))) if hf else 0)+z; p=p+np.array([x,y,h])/a.sc; return p,(x,y,h)
    return P
def gbase(A):
    A=A.copy(); A[...,1]-=A[...,1].mean(1,keepdims=True)*0+A[...,1].mean(); A[...,2]-=np.percentile(A[...,2].min(1),20); return A
def kicks(P,T,f0,f1,n,sp,dt,seed,spread=.25,up=(1.,3.),floor=-9,life=60,z=0.,per=2.,dirn=(1,0)):
    """debris emitted along path at footfalls"""
    rng=np.random.default_rng(seed); t0=np.concatenate([rng.normal(b,.7,n) for b in np.arange(f0,f1,T/per)]); k=len(t0); pos=np.array([P(t)[1] for t in t0]); off=np.stack([rng.normal(0,.45,k),rng.normal(0,.16,k),np.zeros(k)],1); v=np.stack([rng.normal(-.1,.9,k)*sp+dirn[0]*sp*.8,rng.normal(0,.7,k)*sp+dirn[1]*sp*.8,rng.uniform(*up,k)],1)
    return dict(t0=t0,p=pos+off+[0,0,z],v=v,life=np.full(k,life),dt=dt,floor=floor)
@shot
def wolf():
    """wolf running through snowy pines, slow motion, side tracking"""
    hf=lambda x,y: .16*fbm(x,y,8,4,.33)+.05*fbm(x,y,9,3,1.7)
    sky(112,9,.12,dust=1.0,tint=(.95,.98,1.05)); sun(118,17,6.5,(1,.84,.68),.8)
    plate_card(P_+'moran_h.exr',900,36,0,.8,(0,0,1.5),pitch=6,zoff=-14)
    g=ground(-22,60,-4,70,900,hf,snow_mat()); rng=np.random.default_rng(12); nm=needle_mat((.012,.026,.014),(.03,.05,.024),snow=.95); bm=bark_mat('pine',(.55,.5,.47)); cs=[conifer(f'w{i}',9+4*i,20+i,1,nm,bm,dens=.9,crown=.05,width=.2) for i in range(4)]
    pts=[(x,y) for x,y in zip(rng.uniform(-14,46,90),rng.uniform(12.5,55,90)) if not(abs(x-8-y*.25)<3.2 and y<45)]; treeline(cs,pts,rng,(.6,1.1),hf); 
    a=Animal('wolf','grey',strands=460000,rad=1.,sub=3); A=gbase(a.A); T=30.; sp=gait(A,'wolf')*a.sc/T; P=runner(a,A,sp,T,-1.,7.6,.05,hf,-.05); dt=.45/24
    sm_,t,bs,out=mat('sn'); bs.inputs['Base Color'].default_value=(.9,.93,.97,1); e=kicks(P,T,-10,100,1500,.9,dt*1.0,3,up=(.2,2.6)); b=Bits(e,sm_,.0030,3,drag=1.2,rnd=True)
    fl=rng.uniform([-6,1.5,0],[26,22,5],(2600,3)); fe=dict(t0=np.full(2600,-200.),p=fl+[0,0,1.2],v=np.stack([rng.normal(-.25,.15,2600),rng.normal(0,.1,2600),rng.uniform(-.05,.05,2600)],1),life=np.full(2600,999.),dt=dt); fk=Bits(fe,sm_,.0040,5,g=.25,drag=.8,rnd=True)
    cam=camera((0,0,1),(0,8,1),75,2.2,8)
    def up(f):
        a.frame=a.time=f; a.pose(P(f-.25)[0],P(f+.25)[0]); b.pose(f); fk.pose(f)
        def cf(t): x=P(t)[1][0]; h=hand(t,.02,2); return (np.array([-1.+(x+1.)*.93+.1,.2,.62])+h,np.array([x+.18,7.7,.52])+h*.6,7.4)
        keycam(cam,cf,f)
    return up,74,dict(sh=.17,mist=(2,120),extra=lambda f:dict(puffs=[list(P(q)[1])+[f-q] for q in np.arange(f-40,f,T/2) ]))
@shot
def bison():
    """stampede at sunset, dust"""
    hf=lambda x,y: .10*fbm(x,y,18,3,.25)
    sky(-22,11,.12,dust=3.0,tint=(1.15,.95,.78)); sun(-96,15,8.,(1,.64,.36),1.0); plate_card(P_+'gold_h.exr',900,38,0,.62,(0,0,1.2),pitch=6.6,zoff=-14)
    cols=((.045,.036,.016),(.25,.17,.065),(.52,.36,.16)); g,_=grassfield((-60,60,-2,140),(-12,12,1,20),cols,h=.24,dens=(30,2.6),hf=hf,seed=2,wind=.10,seedheads=.3,wd=.005)
    T=20.; V=[]; 
    for i in range(3):
        c=coll(f'b{i}'); a=Animal('bison',None,strands=(460000,300000,300000)[i],rad=1.,sub=3,coll_=c,seed=i,seg=8); dress(a,'bison'); a.A2=gbase(a.A); V.append((a,c,.33*i))
    a0=V[0][0]; sp=gait(a0.A2,'bison')*a0.sc/T*.92; rng=np.random.default_rng(3); H=math.radians(-24); d=np.array([math.cos(H),math.sin(H)]); n_=np.array([-d[1],d[0]])
    lay=[(0,-4.2,0,1.),(1,-1.5,3.1,1.),(2,-7.6,2.2,.93),(1,-10.8,-.3,.97),(2,2.6,6.8,1.02),(0,-5.2,7.2,.95),(1,-13.5,4.9,.9),(2,-2.,11.5,.96),(0,6.5,11.,.98),(1,-9.,11.,1.),(2,-17,8.5,.9),(0,-14.,14.,.95),(1,2.,16.5,.95),(2,11,17,.97),(1,-20,14,.95),(0,-7,20,1.),(2,-25,3.5,.95),(1,7,24,1.)]
    C0=np.array([2.5,12.5]); I=[(inst(V[k][1]),along,lat,s_) for k,along,lat,s_ in lay]
    def W(along,lat,t): p=C0+d*(along+sp*(t-40))+n_*lat; return np.array([p[0],p[1],float(hf(p[0],p[1]))])
    dm,t_,bs,_o=mat('clod'); bs.inputs['Base Color'].default_value=(.10,.065,.04,1); E=[]; r2=np.random.default_rng(7)
    PP=[(lambda al,la: (lambda t:(None,tuple(W(al,la,t)))))(al,la) for _,al,la,_ in lay[:6]]; es=[kicks(q,T,-14+3*i,100,60,1.5,.5/24,i,up=(.5,3.6),spread=.5,dirn=(d[0]*2,d[1]*2)) for i,q in enumerate(PP)]; em={k:np.concatenate([e[k] for e in es]) for k in('t0','p','v','life')}; em.update(dt=.55/24,floor=-1); B=Bits(em,dm,.0075,1,drag=.5)
    cam=camera((0,0,1),(0,9,1),58,2.8,12)
    def up(f):
        for a,c,ph in V:
            a.frame=a.time=f; pp=[rotz(cyc(a.A2,ph+t/T),math.radians(90)+H) for t in(f-.25,f+.25)]; a.pose(*pp)
        for o,al,la,s_ in I: o.scale=(s_,)*3; keyT(o,W(al,la,f-.25),W(al,la,f+.25),f)
        B.pose(f); cf=lambda t:(np.array([-1.2+.012*t,-.2,.75])+hand(t,.05,1),np.array([-1.+.028*t,12,1.35])+hand(t+40,.06,4),np.linalg.norm(W(-4.2,0,t)-np.array([-1.2+.012*t,-.2,.75]))-1.0); keycam(cam,cf,f)
    def ex(f): 
        out=[]
        for k,al,la,s_ in lay: 
            for q in np.arange(f-46,f+1,8): out.append(list(W(al,la,q))+[f-q])
        return dict(puffs=out)
    return up,88,dict(sh=.2,mist=(2,140),extra=ex)
@shot
def eagle():
    """bald eagle soaring before the Tetons"""
    sky(-100,18,.10); sun(-105,22,6.,(1,.86,.70),.6); pc=plate_card(P_+'dawn_h.exr',900,34,-6.5,1.,(0,0,0),pitch=5.2)
    from feather import Eagle; b=Eagle(2.15); sp=[np.ptp(X[:,0]) for X in b.A]; flat=int(np.argmax(sp)); n=len(b.A); cam=camera((0,0,0),(0,9,1),80,2.8,9.); print('flat',flat,n)
    lv=b.A[(flat)%n]
    def P(t):
        k=float(sm(np.array(t),6,34)); ph=(flat/n)-1.0+k*1.0+.02*math.sin(t*.09)*k; p=cyc(b.A,ph)*b.sc; roll=-.42+.16*math.sin(t*.045+.3); c,s_=math.cos(roll),math.sin(roll); x,z=p[:,0].copy(),p[:,2].copy(); p[:,0]=c*x+s_*z; p[:,2]=-s_*x+c*z; p=rotz(p,math.radians(38)); return p+np.array([-1.95+.030*t,8.9-.024*t,1.22-.003*t])
    def up(f): b.pose(P(f-.25),P(f+.25)); keycam(cam,lambda t:(np.array([0,0,0.]),np.array([-1.75+.0285*t,10,1.22])+hand(t,.02,5),10.6-.03*t),f)
    return up,72,dict(sh=.35,mist=(2,120))
def water_mat(rip=1.,flow=(0,1.2),deep=(.010,.016,.014),tscale=1.):
    m,t,bs,out=mat('water'); g=t.N.new('ShaderNodeNewGeometry'); fr=t.N.new('ShaderNodeValue'); fr.name='T'; P=g.outputs['Position']; Tn=fr.outputs[0]; mv=t.vmath('ADD',P,t.comb(t.math('MULTIPLY',Tn,-flow[0]),t.math('MULTIPLY',Tn,-flow[1]),t.math('MULTIPLY',Tn,.35))); n1=t.noise(1.1,4,t.vmath('MULTIPLY',mv,(1.,.55,1.)),dist=.6); n2=t.noise(4.5,4,mv,dist=.9); n3=t.noise(15,3,mv); h=t.math('ADD',t.math('ADD',n1,t.math('MULTIPLY',n2,.33)),t.math('MULTIPLY',n3,.07)); bp=t.add('ShaderNodeBump',Strength=1.,Distance=.12*rip,Height=h)
    a=t.add('ShaderNodeAttribute',{'attribute_name':'foam'}).outputs['Fac']; fn=t.noise(7,7,mv,rough=.68,dist=1.); fo=t.ramp(t.math('ADD',t.math('MULTIPLY',a,1.0),t.math('MULTIPLY',fn,.9)),.92,1.18); c=t.mix(deep,(.72,.76,.78),fo); t.set(bs,'Base Color',c); t.set(bs,'Roughness',t.math('ADD',.035,t.math('MULTIPLY',fo,.6))); bs.inputs['IOR'].default_value=1.33; bs.inputs['Specular IOR Level'].default_value=.6; t.L.new(bp.outputs[0],bs.inputs['Normal']); return m,fr
def rocks(n,area,rng,hf,m,smin=.12,smax=.6,avoid=None):
    import bmesh; cs=[]
    for i in range(5):
        bm=bmesh.new(); bmesh.ops.create_icosphere(bm,subdivisions=5,radius=1); me=bpy.data.meshes.new('rock'); bm.to_mesh(me); bm.free(); V=np.empty(len(me.vertices)*3,'f4'); me.vertices.foreach_get('co',V); V=V.reshape(-1,3); r=np.random.default_rng(i+50); 
        for k in range(16): nrm=r.normal(0,1,3); nrm/=np.linalg.norm(nrm); d_=r.uniform(.55,.9); ex=np.clip(V@nrm-d_,0,None); V-=ex[:,None]*nrm*.93
        V*=[1,.8,.6]; V+= (V/np.linalg.norm(V,axis=1,keepdims=True))*(.05*fbm(V[:,0]*3+i,V[:,1]*3+V[:,2]*2,i,5,1.3,.6))[:,None]; me.vertices.foreach_set('co',V.astype('f4').ravel()); me.shade_smooth(); me.materials.append(m); c=coll(f'r{i}'); c.objects.link(bpy.data.objects.new('r',me)); cs.append(c)
    k=0
    while k<n:
        x=rng.uniform(*area[0]); y=rng.uniform(*area[1])
        if avoid and avoid(x,y): continue
        s_=smin+(smax-smin)*rng.random()**2.5; inst(cs[rng.integers(5)],(x,y,float(hf(np.array(x),np.array(y)))+.05*s_),(rng.normal(0,.3),rng.normal(0,.3),rng.random()*6.28),s_); k+=1
def rock_mat(wet=1):
    m,t,bs,out=mat('rk'); tc=t.N.new('ShaderNodeTexCoord'); g=t.N.new('ShaderNodeNewGeometry'); n=t.noise(2.2,10,tc.outputs['Object'],rough=.65); n2=t.noise(9,6,tc.outputs['Object']); oi=t.N.new('ShaderNodeObjectInfo'); c=t.mix((.055,.05,.046),(.22,.195,.17),n); c=t.mix(c,(.05,.055,.025),t.ramp(n2,.6,.72)); z=t.sep(g.outputs['Position'])[2]; w=t.math('SUBTRACT',1.,t.ramp(z,.05,.22)); t.set(bs,'Base Color',t.mix(c,t.vmath('SCALE',c,scale=.35),w)); t.set(bs,'Roughness',t.math('SUBTRACT',.85,t.math('MULTIPLY',w,.38))); bp=t.add('ShaderNodeBump',Strength=.8,Distance=.12,Height=t.math('ADD',n,t.math('MULTIPLY',n2,.3))); t.L.new(bp.outputs[0],bs.inputs['Normal']); return m
@shot
def bear():
    """grizzly wading a mountain river, backlit"""
    bank=lambda x,y: np.clip((y-15.5-1.2*fbm(x,y*0,4,3,.35))*.35,-.5,1.6)+.12*fbm(x,y,5,4,.8)*(y>14); hf=lambda x,y: np.where(y>12,bank(x,y),-.55+.10*fbm(x,y,6,4,.9))
    sky(112,14,.11,dust=2.,tint=(1.05,.98,.9)); sun(114,18,7.,(1,.74,.48),.8); plate_card(P_+'moran_h.exr',900,36,5.5,.85,(0,0,1.5),pitch=6.2,zoff=-10)
    ground(-50,50,-3,110,500,hf,dirt_mat((.05,.042,.03),(.13,.105,.075),2.2)); rng=np.random.default_rng(31); rm=rock_mat(); av=lambda x,y: (abs(x)<4.2 and 5.5<y<9.4) or (abs(x)<2.2 and y<6)
    rocks(75,((-12,12),(3.2,17)),rng,lambda x,y:np.maximum(hf(x,y),-.12),rm,.12,.75,av); rocks(120,((-30,30),(14.5,20)),rng,hf,rm,.15,.9)
    nm=needle_mat(); bm=bark_mat('pine',(.6,.55,.5)); cs=[conifer(f'c{i}',12+4*i,40+i,0,nm,bm,dens=.8) for i in range(3)]; pts=[(x,y) for x,y in zip(rng.uniform(-55,55,120),rng.uniform(22,95,120)) if not abs(x-4-y*.05)<5+y*.05]; treeline(cs,pts,rng,(.6,1.1),hf)
    cols=((.05,.05,.018),(.20,.17,.06),(.42,.34,.15)); gm=grass_mat(*cols,trans=.5); c2=coll('cl'); [link(bpy.data.objects.new(f'e{i}',blade_mesh(f'e{i}',50,.45,.009,.25,rng,bend=.8,m=gm)),c2) for i in range(4)]; gg=ground(-32,32,17.5,60,200,hf,None,name='gb'); gg.hide_render=True; scatter(gg,c2,5.5,(.6,1.3),.1,1.,3)
    wm,Tn=water_mat(1.,(1.0,-.25)); wx=ground(-50,50,-3,19,900,lambda x,y:.022*fbm(x*1.2,y,9,4,1.1),wm); 
    a=Animal('bearBrown',None,strands=480000,rad=1.,sub=3); adv=walk_advance(a.rig,.50)*a.sc; T=46.
    legs=lambda t:[np.array([-1.9+adv*t/T+o_,7.4+q_]) for o_ in(.62,-.62) for q_ in(.17,-.17)]
    XY=np.array([(v.co.x,v.co.y) for v in wx.data.vertices]); fo=attr(wx.data,'foam','FLOAT','POINT',np.zeros(len(XY)))
    def P(t): p=walk(a.rest,a.rig,(t/T)%1,.50,.10,neck=-.10+.05*math.sin(t*.06),yaw=-.30-.12*math.sin(t*.045)); p=rotz(p,math.radians(90-10)); return p+np.array([-1.9+adv*t/T,7.4-.17*(-1.9+adv*t/T),-.40])/a.sc
    wet,t_,bs,_o=mat('drop'); bs.inputs['Base Color'].default_value=(.86,.91,.94,1); bs.inputs['Roughness'].default_value=.08; bs.inputs['IOR'].default_value=1.33; bs.inputs['Transmission Weight'].default_value=.95; bs.inputs['Alpha'].default_value=1
    def Q(t): return None,(-1.9+adv*t/T+(.62 if int(t*4/T)%2 else -.62),7.4,0.02)
    e=kicks(Q,T,-20,100,1100,.60,.62/24,9,up=(.4,2.4),floor=-.02,per=4.); B=Bits(e,wet,.0023,2,drag=.3,rnd=True)
    cam=camera((0,0,1),(0,8,1),66,2.4,7)
    def up(f):
        a.frame=a.time=f; a.pose(P(f-.25),P(f+.25)); B.pose(f); Tn.outputs[0].default_value=f/24*.75; ff=np.zeros(len(XY))
        for l in legs(f): d_=XY-l; ff+=.30*np.exp(-(d_[:,0]**2+d_[:,1]**2)/.15)+.24*np.exp(-((d_[:,0]-.0+.55)**2/.5+d_[:,1]**2/.06))*1
        ff+=.16*np.clip(fbm(XY[:,0]*.9-f*.02,XY[:,1]*1.6,3,4,.9),0,1); attr(wx.data,'foam','FLOAT','POINT',ff); wx.data.update_tag()
        keycam(cam,lambda t:(np.array([-.5+.006*t,.0,.48])+hand(t,.02,3),np.array([-.85+.016*t,7.4,.60])+hand(t,.012,6),6.9),f)
    return up,76,dict(sh=.35,mist=(2,120))
@shot
def horses():
    """wild horses at a gallop, backlit"""
    hf=lambda x,y: .10*fbm(x,y,28,3,.25); sky(100,12,.13,dust=1.8); sun(104,13,7.,(1,.70,.43),.8); plate_card(P_+'moran_h.exr',900,36,5.5,.85,(0,0,1.2),pitch=6.2,zoff=-16,flip=True)
    cols=((.05,.04,.017),(.28,.19,.075),(.58,.41,.19)); grassfield((-60,60,-2,130),(-10,10,0,17),cols,h=.42,dens=(30,2.6),hf=hf,seed=5,wind=.13,seedheads=.4)
    T=23.; V=[]; specs=[('bay',480000,0.),('black',260000,.37),('buckskin',260000,.68),('grey',200000,.18)]
    for i,(v,n,ph) in enumerate(specs): c=coll(f'h{i}'); a=Animal('horse',v,strands=n,coll_=c,seed=i,seg=4,rad=1.05 if n>4e5 else .95,sub=3,glossy=True); dress(a,'horse',v); a.A2=gbase(a.A); V.append((a,c,ph))
    sp=gait(V[0][0].A2,'horse')*V[0][0].sc/T; lay=[(0,.2,8.6,1.),(1,-2.4,10.6,1.),(2,1.6,11.6,.98),(3,-3.6,13.4,.97),(1,-.6,15.,.95),(0,-6.2,12.,.97),(2,-6.5,16.5,.95),(0,2.6,18.,.95)]; I=[(inst(V[k][1]),x,y,s_) for k,x,y,s_ in lay]
    drift=[.0,.012,-.010,.008,.0,.01,0,0]
    def W(j,x,y,t): X=x+sp*(t-40)+drift[j]*(t-40); return np.array([X,y-.03*X,float(hf(X,y-.03*X))])
    dm,t_,bs,_o=mat('clod'); bs.inputs['Base Color'].default_value=(.10,.065,.04,1); es=[kicks((lambda j,x,y:(lambda t:(None,tuple(W(j,x,y,t)))))(j,x,y),T,-14+3*j,90,55,1.4,.5/24,j,up=(.5,3.4),dirn=(2.2,0)) for j,(_,x,y,_s) in enumerate(lay[:5])]; em={k:np.concatenate([e[k] for e in es]) for k in('t0','p','v','life')}; em.update(dt=.55/24,floor=-1); B=Bits(em,dm,.0075,1,drag=.5)
    cam=camera((0,0,1),(0,9,1),58,2.5,8.4)
    def up(f):
        for a,c,ph in V: a.frame=a.time=f; a.pose(*[rotz(cyc(a.A2,ph+t/T),math.radians(90)-.03) for t in(f-.25,f+.25)])
        for j,(o,x,y,s_) in enumerate(I): o.scale=(s_,)*3; keyT(o,W(j,x,y,f-.25),W(j,x,y,f+.25),f)
        B.pose(f); cx=lambda t: sp*(t-40)*.97; keycam(cam,lambda t:(np.array([cx(t)-.4,.2,.95])+hand(t,.05,7),np.array([cx(t)-.35+.004*t,9,1.18])+hand(t,.04,8),8.3),f)
    return up,76,dict(sh=.17,mist=(2,130),extra=lambda f:dict(puffs=[list(W(j,x,y,q))+[f-q] for j,(_,x,y,_s) in enumerate(lay) for q in np.arange(f-40,f+1,8)]))
@shot
def deer():
    """doe leaping through sunlit forest meadow"""
    hf=lambda x,y: .12*fbm(x,y,38,3,.3); sky(114,19,.10,dust=1.6); sun(116,21,7.,(1,.77,.52),.7); plate_card(P_+'dawn_h.exr',900,34,2,.9,(0,0,1.5),pitch=5.8,zoff=-14,flip=True)
    cols=((.030,.040,.012),(.105,.125,.038),(.27,.23,.095)); grassfield((-45,45,-2,90),(-7,7,1,15),cols,h=.33,dens=(62,5.),hf=hf,seed=7,wind=.12,seedheads=.35,wd=.0034,trans=.32,rough=.72)
    rng=np.random.default_rng(9); nm=needle_mat(); bm=bark_mat('pine',(.7,.62,.55)); cs=[conifer(f'd{i}',14+4*i,60+i,0,nm,bm,dens=.8,crown=.16) for i in range(3)]; treeline(cs,[(x,y) for x,y in zip(rng.uniform(-40,40,95),rng.uniform(19,80,95)) if abs(x-1-y*.1)>2.5],rng,(.6,1.15),hf)
    a=Animal('deer',None,strands=460000,rad=1.0,sub=3); A=gbase(a.A); T=34.; sp=gait(A,'deer')*a.sc/T; P=runner(a,A,sp,T,-2.9,8.6,-.06,hf,.02,.1); c=coll('d2'); b=Animal('deer',None,strands=220000,rad=.95,coll_=c,seed=4); PB=runner(b,A,sp*.97,T*1.03,-5.6,11.6,-.05,hf,.02,.55); link(bpy.data.objects.new('ix',None)); ib=inst(c)
    cam=camera((0,0,1),(0,9,1),58,2.6,8.4)
    def up(f):
        a.frame=a.time=b.frame=b.time=f; a.pose(P(f-.25)[0],P(f+.25)[0]); b.pose(PB(f-.25)[0],PB(f+.25)[0]); keycam(cam,lambda t:(np.array([P(t)[1][0]*.80-.2,.1,1.05])+hand(t,.03,9),np.array([P(t)[1][0]*.93+.34,8.6,1.17])+hand(t,.03,11),8.3),f)
    return up,50,dict(sh=.17,mist=(2,110))
@shot
def cougar():
    """mountain lion stalking through tall grass toward camera, dusk"""
    hf=lambda x,y: .06*fbm(x,y,48,3,.4); sky(35,7,.075,dust=2.2,tint=(1.,.94,.95)); sun(35,9,4.2,(1,.58,.32),.9); plate_card(P_+'gold_h.exr',900,38,0,.5,(0,0,1.),pitch=6,zoff=-20)
    cols=((.045,.038,.016),(.26,.185,.08),(.55,.41,.21)); av=lambda X,Y: 1-.86*np.exp(-((X-.1*Y+.5)**2)/.10)*(Y<9)*(Y>1); grassfield((-40,40,-1,90),(-5,5,.7,12),cols,h=.62,dens=(46,3.),hf=hf,seed=8,wind=.10,seedheads=.5,mask={'mk':av})
    a=Animal('mountainlion',None,strands=190000,rad=.85); adv=walk_advance(a.rig,.50)*a.sc; T=50.
    def P(t): p=walk(a.rest,a.rig,(t/T)%1,.50,.09,neck=-.16+.02*math.sin(t*.05),nod=.02,yaw=-.10); p=rotz(p,math.radians(-9)); d_=adv*t/T; y=6.4-d_*.99; return p+np.array([-.5+.1*y,y,-.03])/a.sc
    cam=camera((0,0,.6),(0,5,.6),88,2.0,5)
    def up(f): a.frame=a.time=f; a.pose(P(f-.25),P(f+.25)); hd=lambda t:(P(t)[a.headv].mean(0)*a.sc); keycam(cam,lambda t:(np.array([-.42,.0,.58])+hand(t,.010,4),hd(t)*[.8,1,.9]+np.array([-.08,0,.03]),np.linalg.norm(hd(t)-np.array([-.42,0,.58]))-.06),f)
    return up,60,dict(mist=(1.5,90))
@shot
def wolfeye():
    """extreme close-up: wolf lifts its gaze in falling snow"""
    sky(-105,16,.11,dust=1.,tint=(.95,.98,1.06)); sun(-118,17,4.2,(1,.82,.64),1.2); plate_card(P_+'moran_h.exr',900,36,0,.8,(0,0,.7),pitch=5.5,zoff=-10); ground(-20,20,-3,60,200,lambda x,y:.1*fbm(x,y,8,3,.5),snow_mat()); rng=np.random.default_rng(2); nm=needle_mat((.012,.026,.014),(.03,.05,.024),snow=.95); bm=bark_mat(); cs=[conifer(f'w{i}',10+3*i,20+i,1,nm,bm,dens=.7) for i in range(3)]; treeline(cs,[(x,y) for x,y in zip(rng.uniform(-14,14,34),rng.uniform(9,36,34))],rng,(.6,1.1))
    a=Animal('wolf','grey',strands=420000,rad=1.,seg=6,sub=3); m,t,bs,_=mat('sn'); bs.inputs['Base Color'].default_value=(.9,.93,.97,1); n=900; fe=dict(t0=np.full(n,-100.),p=rng.uniform([-2,.6,0],[2.5,6,2.6],(n,3))+[0,0,.8],v=np.stack([rng.normal(-.12,.08,n),rng.normal(0,.05,n),rng.uniform(-.05,.05,n)],1),life=np.full(n,999.),dt=.5/24); fk=Bits(fe,m,.0024,5,g=.15,drag=.8,rnd=True)
    cam=camera((0,0,.7),(0,2,.7),100,2.8,2)
    def P(t): k=float(sm(np.array(t),8,34)); p=bend_neck(a.rest,-.34+.40*k+.012*math.sin(t*.12),-.62+.50*k,a.rest); p=rotz(p,math.radians(22)); return p+np.array([-.05,2.75,.0])/a.sc
    H=P(40)[a.headv].mean(0)*a.sc; print('head',H)
    def up(f): a.frame=a.time=f; a.pose(P(f-.25),P(f+.25)); fk.pose(f); keycam(cam,lambda t:(np.array([H[0]-.22,.35,H[2]+.05])+hand(t,.004,4),H+np.array([.03-.0004*t,0,.03])+hand(t,.002,2),np.linalg.norm(H-np.array([H[0]-.22,.35,H[2]+.05]))-.075),f)
    return up,60,dict(mist=(1,60))
@shot
def elkhead():
    """elk bugling close up, breath backlit"""
    hf=lambda x,y: .1*fbm(x,y,3,3,.35); sky(100,11,.09,dust=2.2); sun(104,14,6.2,(1,.68,.42),.8); plate_card(P_+'dawn_h.exr',900,34,-14,.9,(0,0,1.5),pitch=5.4,zoff=-14); cols=((.05,.045,.018),(.30,.215,.085),(.62,.46,.22)); grassfield((-40,40,2,110),(-6,6,3,16),cols,h=.5,dens=(16,2.6),hf=hf,seed=1,wind=.1); rng=np.random.default_rng(4); nm=needle_mat(); bm=bark_mat(); cs=[conifer(f'con{i}',15+3*i,i,0,nm,bm,dens=.7) for i in range(3)]; treeline(cs,[(x,y) for x,y in zip(rng.uniform(-50,50,50),rng.uniform(45,100,50))],rng,(.6,1.1),hf)
    a=Animal('elk',None,strands=620000,rad=1.,seg=5,sub=3); cam=camera((0,0,1.5),(0,4,1.5),85,2.4,4)
    def P(t): k=float(sm(np.array(t),2,30)); p=bend_neck(a.rest,.34+.42*k+.012*math.sin(t*.3)*k,-.16,a.rest); p=rotz(p,math.radians(90-16)); return p+np.array([-1.05,5.6,-.02])/a.sc
    H=P(40)[a.headv].mean(0)*a.sc; print('head',H)
    def up(f): a.frame=a.time=f; a.pose(P(f-.25),P(f+.25)); keycam(cam,lambda t:(np.array([-.25,.2,1.25])+hand(t,.01,4),H+np.array([-.36+.0006*t,0,.18])+hand(t,.006,2),5.2),f)
    return up,60,dict(sh=.35,mist=(2,120),extra=lambda f:dict(head=[float(x) for x in P(f)[a.headv].mean(0)*a.sc]))
@shot
def howl():
    """wolf howling on a ridge against a huge low sun"""
    sky(0,6,.05,dust=3.,tint=(1.2,.8,.6)); sun(0,6,3.2,(1,.45,.18),1.); m,t,bs,out=mat('sky'); t.N.remove(bs); g=t.N.new('ShaderNodeNewGeometry'); pz=t.sep(g.outputs['Position']); r=t.vmath('DISTANCE',g.outputs['Position'],(6.,300.,31.)); z=t.ramp(pz[2],-10.,95.); c=t.mix((.95,.30,.075),(.16,.07,.085),t.math('POWER',z,.62)); gl=t.math('POWER',t.math('SUBTRACT',1.,t.ramp(r,18.,130.)),2.4); c=t.mix(c,(1.6,.62,.18),t.math('MULTIPLY',gl,.8)); n=t.noise(.035,6,t.vmath('MULTIPLY',g.outputs['Position'],(.35,1.,2.6)),dist=.5); c=t.mix(c,(.34,.10,.06),t.math('MULTIPLY',t.ramp(n,.50,.68),.55)); d_=t.math('SUBTRACT',1.,t.ramp(r,18.4,18.9)); c=t.mix(c,t.mix((5.,2.1,.62),(3.2,1.0,.24),t.ramp(t.math('ADD',pz[2],t.math('MULTIPLY',n,14.)),44.,20.)),d_); e=t.N.new('ShaderNodeEmission'); t.L.new(c,e.inputs[0]); t.L.new(e.outputs[0],out.inputs[0]); m.cycles.emission_sampling='NONE'; pl=link(bpy.data.objects.new('bg',mesh('bg',[(-200,300,-60),(200,300,-60),(200,300,140),(-200,300,140)],[(0,1,2,3)],m,False))); pl.visible_shadow=False
    hf=lambda x,y: 1.55-.020*(x-.2)**2-.16*np.clip(np.abs(y-14)-.9,0,None)**1.3+.16*fbm(x,y,61,5,.9,.55); ground(-16,18,9,24,700,hf,rock_mat()); rng=np.random.default_rng(5); cols=((.03,.02,.01),(.12,.07,.03),(.5,.30,.12)); gm=grass_mat(*cols); c2=coll('cl'); [link(bpy.data.objects.new(f'e{i}',blade_mesh(f'e{i}',26,.34,.006,.10,rng,bend=.8,m=gm,seedheads=.4)),c2) for i in range(4)]; gg=ground(-12,14,12.6,16,200,hf,None,name='gb'); gg.hide_render=True; scatter(gg,c2,5.,(.4,1.2),.16,1.2,3); nm=needle_mat(); bm=bark_mat(); cs=[conifer(f'k{i}',5+i,80+i,0,nm,bm,dens=1.,crown=.1) for i in range(2)]; treeline(cs,[(-5.9,17.5),(-7.4,18),(-4.9,19),(8.6,17.),(9.7,18.4)],rng,(.7,1.1),lambda x,y:hf(x,y)-.1)
    a=Animal('wolf','grey',strands=170000,rad=1.); cam=camera((0,0,1),(0,14,2),70,4.,14.)
    def P(t): k=float(sm(np.array(t),6,38)); p=bend_neck(a.rest,.05+.92*k+.018*math.sin(t*.35)*k,0,a.rest); p=rotz(p,math.radians(90)); return p+np.array([.55,14.,float(hf(.55,14.))-.02])/a.sc
    def up(f): a.frame=a.time=f; a.pose(P(f-.25),P(f+.25)); keycam(cam,lambda t:(np.array([0,.0+.012*t,1.35])+hand(t,.01,2),np.array([.62,14,2.35])+hand(t,.01,3),13.8-.012*t),f)
    return up,108,dict(mist=(2,300))
@shot
def bearhead():
    """grizzly close-up, rising from golden grass"""
    hf=lambda x,y: .06*fbm(x,y,48,3,.4); sky(-80,12,.10,dust=2.); sun(-86,14,6.,(1,.72,.45),.9); plate_card(P_+'dawn_h.exr',900,34,10,.85,(0,0,1.),pitch=6,zoff=-20)
    cols=((.045,.038,.016),(.26,.185,.08),(.55,.41,.21)); grassfield((-40,40,-1,100),(-4,4,1.6,12),cols,h=.55,dens=(26,3.),hf=hf,seed=8,wind=.10,seedheads=.5); rng=np.random.default_rng(4); nm=needle_mat(); bm=bark_mat(); cs=[conifer(f'con{i}',15+3*i,i,0,nm,bm,dens=.7) for i in range(3)]; treeline(cs,[(x,y) for x,y in zip(rng.uniform(-40,40,60),rng.uniform(30,90,60))],rng,(.6,1.1),hf)
    a=Animal('bearBrown',None,strands=430000,rad=1.,seg=6,sub=3); cam=camera((0,0,1.),(0,4,1.),95,2.6,4)
    def P(t): k=float(sm(np.array(t),4,36)); p=bend_neck(a.rest,-.42+.50*k+.012*math.sin(t*.13),-.30-.42*k,a.rest); p=rotz(p,math.radians(58)); return p+np.array([-.95,5.3,-.05])/a.sc
    H=P(40)[a.headv].mean(0)*a.sc; print('head',H)
    def up(f): a.frame=a.time=f; a.pose(P(f-.25),P(f+.25)); keycam(cam,lambda t:(np.array([-.35,.25,1.08])+hand(t,.007,4),H+np.array([-.10-.0004*t,0,.02])+hand(t,.004,2),np.linalg.norm(H-np.array([-.35,.25,1.08]))-.12),f)
    return up,60,dict(mist=(2,110))
# ---------- driver ----------
def go(name,f0,f1,step,spp,scale,out):
    sc=reset(1280,536,spp); sc.render.resolution_percentage=int(scale*100); bpy.context.preferences.edit.keyframe_new_interpolation_type='LINEAR'
    c=sc.cycles; c.adaptive_min_samples=6; c.adaptive_threshold=float(os.environ.get('ATH','.04'))
    up,n,meta=SH[name](); sc.render.motion_blur_shutter=meta.get('sh',.5); f1=min(f1,n) if f1>0 else n; ms=wild.SC.world.mist_settings; ms.start,ms.depth=meta['mist']; ms.falloff='LINEAR'; wild.SC.view_layers[0].use_pass_mist=True
    im=sc.render.image_settings
    try: im.media_type='MULTI_LAYER_IMAGE'
    except Exception: pass
    im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'; im.exr_codec='DWAA'
    os.makedirs(out,exist_ok=True); print('built',name,n,flush=True)
    for f in range(f0,f1,step):
        p=f'{out}/{name}_{f:04d}'
        if os.path.exists(p+'.exr'): continue
        t0=time.time(); up(f); sc.frame_set(f); cam=sc.camera; ev=cam.evaluated_get(bpy.context.evaluated_depsgraph_get()); json.dump(dict(M=[list(r) for r in ev.matrix_world],lens=cam.data.lens,mist=meta['mist'],f=f,extra=meta.get('extra',lambda f:{})(f)),open(p+'.json','w'),default=float); t1=time.time()
        sc.render.filepath=p+'_tmp.exr'; bpy.ops.render.render(write_still=True); os.rename(p+'_tmp.exr',p+'.exr'); print('FRAME',name,f,'upd %.1f render %.1f'%(t1-t0,time.time()-t1),flush=True)
if __name__=='__main__':
    a=sys.argv; go(a[1],int(a[2]),int(a[3]),int(a[4]),int(a[5]),float(a[6]),a[7])
