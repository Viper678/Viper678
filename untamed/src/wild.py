import bpy,numpy as np,math,sys,os,warnings; warnings.filterwarnings('ignore')
S=os.environ['WS']; sys.path.insert(0,S+'/src')
from animals import *
from scipy.spatial import cKDTree
SC=None
def reset(w=1280,h=536,spp=48,bounces=4):
    global SC
    _sg.clear(); hairmats.clear()
    bpy.ops.wm.read_factory_settings(use_empty=True); SC=bpy.context.scene; r=SC.render; r.engine='CYCLES'; c=SC.cycles
    r.resolution_x,r.resolution_y=w,h; c.samples=spp; c.use_adaptive_sampling=True; c.adaptive_threshold=.03; c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'; c.denoising_input_passes='RGB_ALBEDO_NORMAL'; c.denoising_prefilter='FAST'
    c.max_bounces=bounces; c.diffuse_bounces=2; c.glossy_bounces=2; c.transmission_bounces=3; c.transparent_max_bounces=6; c.sample_clamp_indirect=4; c.sample_clamp_direct=30; c.caustics_reflective=False; c.caustics_refractive=False
    r.use_persistent_data=True; r.use_motion_blur=True; r.motion_blur_shutter=.5; r.film_transparent=False; c.pixel_filter_type='BLACKMAN_HARRIS'
    SC.cycles_curves.shape='RIBBONS'; SC.cycles_curves.subdivisions=2; r.threads_mode='AUTO'
    SC.render.fps=24; SC.view_settings.view_transform='Standard'; r.image_settings.file_format='OPEN_EXR'; r.image_settings.color_depth='16'
    SC.frame_start=0; SC.frame_end=2000; return SC
# ---------- node helper ----------
class NT:
    def __init__(s,tree): s.t=tree; s.N=tree.nodes; s.L=tree.links
    def add(s,typ,props=None,**inp):
        n=s.N.new(typ)
        for k,v in (props or {}).items(): setattr(n,k,v)
        for k,v in inp.items(): s.set(n,k.replace('_',' ') if k.replace('_',' ') in n.inputs else k,v)
        return n
    def set(s,n,k,v):
        i=n.inputs[k] if not isinstance(k,int) else n.inputs[k]
        if hasattr(v,'node'): s.L.new(v,i)
        else:
            if i.type=='RGBA' and not np.isscalar(v) and len(v)==3: v=(*v,1)
            i.default_value=v
    def math(s,op,a,b=0.,c=None,clamp=False):
        n=s.N.new('ShaderNodeMath'); n.operation=op; n.use_clamp=clamp; s.set(n,0,a); s.set(n,1,b); 
        if c is not None: s.set(n,2,c)
        return n.outputs[0]
    def ramp(s,v,a,b): return s.math('DIVIDE',s.math('SUBTRACT',v,a),b-a,clamp=True)
    def mix(s,a,b,f,mode='MIX'):
        n=s.N.new('ShaderNodeMix'); n.data_type='RGBA'; n.blend_type=mode; s.set(n,0,f); s.set(n,6,a); s.set(n,7,b); return n.outputs[2]
    def noise(s,scale,detail=4,vec=None,rough=.5,dist=0,out=0,dims='3D',w=None):
        n=s.N.new('ShaderNodeTexNoise'); n.noise_dimensions=dims; n.inputs['Scale'].default_value=scale; n.inputs['Detail'].default_value=detail; n.inputs['Roughness'].default_value=rough; n.inputs['Distortion'].default_value=dist
        if vec is not None: s.L.new(vec,n.inputs['Vector'])
        if w is not None: s.set(n,'W',w)
        return n.outputs[out]
    def vmath(s,op,a,b=None,scale=None):
        n=s.N.new('ShaderNodeVectorMath'); n.operation=op; s.set(n,0,a)
        if b is not None: s.set(n,1,b)
        if scale is not None: s.set(n,'Scale',scale)
        return n.outputs['Value'] if op in('LENGTH','DOT_PRODUCT','DISTANCE') else n.outputs[0]
    def comb(s,x=0.,y=0.,z=0.): n=s.N.new('ShaderNodeCombineXYZ'); s.set(n,0,x);s.set(n,1,y);s.set(n,2,z); return n.outputs[0]
    def sep(s,v): n=s.N.new('ShaderNodeSeparateXYZ'); s.L.new(v,n.inputs[0]); return n.outputs
def mat(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; t=NT(m.node_tree); return m,t,t.N.get('Principled BSDF'),t.N.get('Material Output')
def link(o,coll=None): (coll or SC.collection).objects.link(o); return o
def coll(name,hidden=True):
    c=bpy.data.collections.new(name)
    if not hidden: SC.collection.children.link(c)
    return c
def inst(c,loc=(0,0,0),rot=(0,0,0),sc=1.):
    e=bpy.data.objects.new('i_'+c.name,None); e.instance_type='COLLECTION'; e.instance_collection=c; e.location=loc; e.rotation_euler=rot; e.scale=(sc,)*3 if np.isscalar(sc) else sc; return link(e)
def mesh(name,V,F,m=None,smooth=True):
    me=bpy.data.meshes.new(name); V=np.asarray(V,'f4'); me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel())
    if isinstance(F,np.ndarray): k=F.shape[1]; me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.ravel().astype('i4')); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(0,F.size,k,dtype='i4'))
    else: 
        L=np.concatenate(F).astype('i4'); ln=np.array([len(f) for f in F]); me.loops.add(len(L)); me.loops.foreach_set('vertex_index',L); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.r_[0,np.cumsum(ln)[:-1]].astype('i4'))
    me.update(calc_edges=True); me.validate()
    if smooth: me.shade_smooth()
    if m: me.materials.append(m)
    return me
def attr(d,name,typ,dom,arr):
    a=d.attributes.get(name) or d.attributes.new(name,typ,dom); k='vector' if typ=='FLOAT_VECTOR' else 'color' if typ=='FLOAT_COLOR' else 'value'; a.data.foreach_set(k,np.asarray(arr,'f4').ravel()); return a
_sg={}
def shutter_group(kind):
    """GN: position = mix(pA,pB, shutter time). Frame F window: [F-.25,F+.25]"""
    g=bpy.data.node_groups.new('shutter','GeometryNodeTree'); g.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    t=NT(g); gi=g.nodes.new('NodeGroupInput'); go=g.nodes.new('NodeGroupOutput'); st=g.nodes.new('GeometryNodeInputSceneTime')
    fr=t.math('ADD',st.outputs['Frame'],1000.5); fr=t.math('FRACT',fr); f=t.math('ADD',t.math('MULTIPLY',t.math('SUBTRACT',fr,.5),2.),.5)
    def na(n): a=g.nodes.new('GeometryNodeInputNamedAttribute'); a.data_type='FLOAT_VECTOR'; a.inputs[0].default_value=n; return a.outputs[0]
    A,B=na('pA'),na('pB'); d=t.vmath('SUBTRACT',B,A); s=t.vmath('SCALE',d,scale=f); p=t.vmath('ADD',A,s); sp_=g.nodes.new('GeometryNodeSetPosition'); g.links.new(gi.outputs[0],sp_.inputs[0]); g.links.new(p,sp_.inputs['Position']); g.links.new(sp_.outputs[0],go.inputs[0]); return g
def shutter(o):
    if 'g' not in _sg: _sg['g']=shutter_group(0)
    m=o.modifiers.new('sh','NODES'); m.node_group=_sg['g']
# ---------- coats ----------
def pal(*c): return np.array(c,'f8')
def lerp(a,b,w): w=np.asarray(w)[...,None]; return a*(1-w)+b*w
def coat(name,variant,X,src,ncol):
    """X: rest verts (scaled m), returns dict of per-vertex: col(3), tip(3), length(m), dens(0..1), lay(0..1), dir(3)"""
    n=len(X); c=COW if len(X)>=494 and name not in('bison','eagle','raven') else None
    H=X[:,2]/X[:494,2].max() if n>494 else X[:,2]/X[:,2].max()
    L=np.full(n,.02); dens=np.ones(n); lay=np.full(n,.86); D=np.tile([0,1.,-.35],(n,1))
    if c is not None:
        pad=lambda a,v: np.r_[a,np.full(n-494,v)]
        cz=pad(c[:,2],999.); cy=pad(c[:,1],-120.); head=pad(sm(-c[:,1],74,90)*sm(c[:,2],100,118),0.); neck=pad(sm(-c[:,1],30,60)*sm(c[:,2],70,85),0.)*(1-head)
        leg=pad(1-sm(c[:,2],52,86),0.); foot=pad(1-sm(c[:,2],5,9),0.); lowleg=pad(1-sm(c[:,2],30,62),0.)
        tail=pad(((c[:,1]>140)&(np.abs(c[:,0])<9)&(c[:,2]>60)).astype(float),0.); rump=pad(sm(c[:,1],118,146)*sm(c[:,2],88,104),0.)
        belly=pad((1-sm(c[:,2],70,86))*sm(c[:,2],52,62)*(np.abs(c[:,0])<24),0.); back=pad(sm(c[:,2],128,148)*(1-sm(-c[:,1],60,80)),0.)
        D=lerp(D,np.tile([0,.25,-1.],(n,1)),leg); D=lerp(D,np.tile([0,1.,-.7],(n,1)),neck); D=lerp(D,np.tile([0,1.,.25],(n,1)),head); D=lerp(D,np.tile([0,.2,-1.],(n,1)),tail)
    k=1.
    if name=='elk':
        col=lerp(np.tile(pal(.36,.255,.155),(n,1)),pal(.27,.185,.115),back*.6); col=lerp(col,pal(.070,.042,.026),np.clip(neck*1.1,0,1)); col=lerp(col,pal(.115,.072,.044),head*.85); col=lerp(col,pal(.060,.037,.024),leg*.92); col=lerp(col,pal(.075,.048,.030),belly*.85); col=lerp(col,pal(.62,.51,.36),np.clip(rump+tail,0,1)*.9)
        L=.029+.060*neck-.019*head-.018*lowleg; under=neck*pad(1-sm(c[:,2],100,125),0); L=L+.07*under; lay=.9-.25*under
    elif name in('deer','pronghorn'):
        col=lerp(np.tile(pal(.205,.125,.072),(n,1)),pal(.105,.066,.042),back*.8); col=lerp(col,pal(.72,.67,.58),belly); col=lerp(col,pal(.29,.19,.115),lowleg*.7); col=lerp(col,pal(.78,.74,.67),tail*.8); thr=neck*pad(1-sm(c[:,2],108,122),0); up_=neck*pad(sm(-c[:,1],62,82)*(1-sm(c[:,2],112,124)),0); col=lerp(col,pal(.74,.69,.60),np.clip(up_*1.3,0,1)); col=lerp(col,pal(.34,.25,.17),thr*.5*(1-up_)); chin=head*pad(1-sm(c[:,2],110,122),0); col=lerp(col,pal(.72,.67,.58),chin*.85); L=.023+.030*tail-.013*head-.012*lowleg+.006*belly; lay=.90-.05*(1-head)
    elif name=='wolf':
        P={'grey':((.185,.172,.158),(.040,.038,.038),(.56,.525,.475)),'black':((.028,.026,.026),(.012,.011,.011),(.09,.08,.07)),'white':((.62,.57,.50),(.42,.38,.33),(.78,.74,.68))}[variant or 'grey']
        col=lerp(np.tile(pal(*P[0]),(n,1)),pal(*P[1]),np.clip(back+.5*tail,0,1)*.8); col=lerp(col,pal(*P[2]),np.clip(belly+lowleg*.85,0,1)); face=head*pad(1-sm(c[:,2],128,146),0); col=lerp(col,pal(*P[2]),face*.8); thr=neck*pad(1-sm(c[:,2],100,120),0); col=lerp(col,pal(*P[2]),thr*.6)
        L=.045+.045*neck+.055*tail+.012*belly-.03*head-.024*lowleg; lay=.72-.0*neck; k=1.
    elif name in('bearBrown','bearBlack'):
        b=pal(.115,.058,.030) if name=='bearBrown' else pal(.018,.014,.012); col=np.tile(b,(n,1)); hump=pad(sm(-c[:,1],-60,0)*sm(c[:,2],115,140),0.)*(1-head); col=lerp(col,b*2.3,np.clip(hump+neck*.5,0,1)*.6); col=lerp(col,b*.45,leg*.85); col=lerp(col,b*1.7,head*.5)
        L=.075+.03*neck+.02*belly-.05*head-.02*lowleg; lay=.70
    elif name=='horse':
        P={'bay':((.105,.034,.012),(.010,.007,.006)),'black':((.009,.007,.006),(.008,.007,.007)),'buckskin':((.34,.195,.080),(.02,.014,.011)),'chestnut':((.21,.07,.025),(.25,.10,.04)),'grey':((.42,.40,.38),(.16,.15,.15)),'palomino':((.48,.28,.11),(.75,.66,.52))}[variant or 'bay']
        col=np.tile(pal(*P[0]),(n,1)); pts=np.clip(lowleg*1.3+.5*head*pad(1-sm(c[:,2],112,130),0),0,1); col=lerp(col,pal(*P[1]) if variant not in('chestnut','palomino') else pal(*P[0])*.9,pts*.9); L=.0135-.006*head-.004*lowleg; lay=.93
    elif name=='mountainlion':
        col=lerp(np.tile(pal(.36,.215,.115),(n,1)),pal(.27,.15,.075),back*.7); col=lerp(col,pal(.66,.56,.44),belly); mz=head*pad(1-sm(c[:,2],112,126),0); col=lerp(col,pal(.62,.52,.42),mz*.8); L=.017+.006*belly+.01*tail-.008*head; lay=.88
    elif name=='fox':
        col=lerp(np.tile(pal(.42,.15,.04),(n,1)),pal(.30,.10,.03),back*.5); col=lerp(col,pal(.72,.66,.58),belly); col=lerp(col,pal(.025,.018,.015),lowleg); L=.028+.05*tail+.02*neck-.018*head-.016*lowleg; lay=.75
    elif name=='moose':
        col=lerp(np.tile(pal(.055,.032,.020),(n,1)),pal(.17,.12,.085),lowleg*.8); col=lerp(col,pal(.10,.06,.038),back); L=.035+.05*neck-.02*head; lay=.8
    elif name=='bison':
        y=X[:,1]/np.ptp(X[:,1]); y=(X[:,1]-X[:,1].min())/np.ptp(X[:,1]); front=1-sm(y,.36,.52); hd=1-sm(y,.12,.24); h=H
        col=lerp(np.tile(pal(.115,.060,.030),(n,1)),pal(.030,.017,.011),front*.92); cape=front*sm(h,.62,.85)*(1-hd); col=lerp(col,pal(.17,.095,.048),cape*.75); L=.028+.075*front; low=1-sm(h,.30,.42); L=L*(1-low*.55)+.09*front*low*(h>.2); hd2=1-sm(y,.10,.17); poll=hd2*sm(h,.70,.80); beard=hd2*(1-sm(h,.30,.38)); L=lerp(L[:,None],np.array([.026]),hd2)[:,0]+.085*poll+.13*beard; dens=dens*(1+0*L); lay=.62-.0*front; D=np.tile([0,.6,-.8],(n,1)); D=lerp(D,np.tile([0,.3,-1.],(n,1)),hd)
        foot=1-sm(h,.02,.05); head=hd
    else: raise KeyError(name)
    if c is not None or name=='bison': dens=dens*(1-foot)
    if c is not None:
        fz=pad(c[:,2],0)
        for ce in(492,493):
            dd=np.linalg.norm(X-X[ce],axis=1); rr=np.linalg.norm(X[484]-X[492])
            if name in('wolf','fox','mountainlion','deer','elk'): col=lerp(col,col*.25,np.clip(1.6-dd/(rr*1.9),0,1)*.9)
        if name=='wolf': fore=head*pad(sm(c[:,2],140,152),0)*pad(1-sm(np.abs(c[:,0]),12,22),0); col=lerp(col,pal(*P[1])*1.3,fore*.75)
    # source paint: nose / eyes / hooves / inner mouth -> no fur
    if ncol is not None: dens=dens*(1-ncol)
    dens[494:]=0 if c is not None else dens[494:]
    return dict(col=col,L=np.maximum(L,.004)*k,dens=dens,lay=lay if np.ndim(lay) else np.full(n,lay),dir=D,head=head if c is not None or name=='bison' else np.zeros(n))
SIZE=dict(elk=2.35,deer=1.65,wolf=1.35,bearBrown=2.15,bearBlack=1.7,horse=2.45,mountainlion=1.75,fox=.95,moose=2.7,bison=3.0) # body length (m) along y
hairmats={}
def hair_mat(gloss=.35,rough=.45):
    key=(gloss,rough)
    if key in hairmats: return hairmats[key][0]
    m,t,bs,out=mat('hair'); t.N.remove(bs); a=t.add('ShaderNodeAttribute',{'attribute_name':'col'}); hi=t.N.new('ShaderNodeHairInfo')
    h=t.add('ShaderNodeBsdfHairPrincipled',{'model':'CHIANG','parametrization':'COLOR'}); c=t.mix(t.vmath('SCALE',a.outputs[0],scale=.55),a.outputs[0],t.ramp(hi.outputs['Intercept'],.0,.6)); tp_=t.add('ShaderNodeAttribute',{'attribute_name':'tip'}); c=t.mix(c,tp_.outputs[0],t.ramp(hi.outputs['Intercept'],.50,.72)); t.set(h,'Color',c); h.inputs['Roughness'].default_value=rough; h.inputs['Radial Roughness'].default_value=.55; h.inputs['Coat'].default_value=gloss*.3; h.inputs['Random Roughness'].default_value=.2
    d=t.N.new('ShaderNodeBsdfDiffuse'); t.set(d,'Color',c); mx=t.N.new('ShaderNodeMixShader'); mx.inputs[0].default_value=.35; t.L.new(h.outputs[0],mx.inputs[1]); t.L.new(d.outputs[0],mx.inputs[2]); t.L.new(mx.outputs[0],out.inputs[0]); hairmats[key]=(m,); return m
def skin_mat(wet=0):
    m,t,bs,out=mat('skin'); a=t.add('ShaderNodeAttribute',{'attribute_name':'col'}); b=t.add('ShaderNodeAttribute',{'attribute_name':'bare'}); 
    g=t.N.new('ShaderNodeTexCoord'); n=t.noise(60,6,g.outputs['Generated']); col=t.mix(t.vmath('SCALE',a.outputs[0],scale=.55),t.mix((.012,.010,.009),(.03,.024,.02),n),b.outputs['Fac']); t.set(bs,'Base Color',col); t.set(bs,'Roughness',t.math('SUBTRACT',.75,t.math('MULTIPLY',b.outputs['Fac'],.22))); t.set(bs,'Specular IOR Level',t.math('SUBTRACT',.5,t.math('MULTIPLY',b.outputs['Fac'],.30)))
    vo=t.add('ShaderNodeTexVoronoi',{'feature':'DISTANCE_TO_EDGE'},Scale=520.,Vector=t.add('ShaderNodeAttribute',{'attribute_name':'rest'}).outputs['Vector']); bp=t.add('ShaderNodeBump',Strength=.3,Distance=.0010,Height=t.math('ADD',t.ramp(vo.outputs[0],.0,.22),n)); t.L.new(bp.outputs[0],bs.inputs['Normal']); return m
def coat_mat(grey=0.):
    """short glossy coat: sheen, streaky micro-relief along the lie of the hair"""
    m,t,bs,out=mat('coat'); a=t.add('ShaderNodeAttribute',{'attribute_name':'col'}); b=t.add('ShaderNodeAttribute',{'attribute_name':'bare'}).outputs['Fac']; r=t.add('ShaderNodeAttribute',{'attribute_name':'rest'}).outputs['Vector']
    st=t.noise(1.,4,t.vmath('MULTIPLY',r,(420.,55.,300.)),dist=.6); md=t.noise(9.,5,r); vn=t.noise(26.,3,r,dist=1.6); sp_=t.ramp(t.noise(13.,2,r,dist=.8),.42,.62)
    c=t.mix(t.vmath('SCALE',a.outputs[0],scale=.70),t.vmath('SCALE',a.outputs[0],scale=.98),md); c=t.mix(t.vmath('SCALE',c,scale=.78),t.vmath('SCALE',c,scale=1.2),st)
    if grey: c=t.mix(t.vmath('SCALE',c,scale=.38),c,sp_)
    t.set(bs,'Base Color',t.mix(c,(.014,.012,.011),b)); t.set(bs,'Roughness',t.math('ADD',.45,t.math('MULTIPLY',st,.24))); bs.inputs['Specular IOR Level'].default_value=.55; bs.inputs['Coat Weight'].default_value=.09; bs.inputs['Coat Roughness'].default_value=.36; bs.inputs['Sheen Weight'].default_value=.04; bs.inputs['Sheen Roughness'].default_value=.45
    h=t.math('ADD',t.math('MULTIPLY',st,.0009),t.math('ADD',t.math('MULTIPLY',md,.010),t.math('MULTIPLY',vn,.0022))); bp=t.add('ShaderNodeBump',Strength=.75,Distance=1.,Height=h); t.L.new(bp.outputs[0],bs.inputs['Normal']); return m
def muscles(V,N):
    """surface anatomy of a standing horse, metres; y: head(-) to tail(+)"""
    y,z=V[:,1],V[:,2]; d=np.zeros(len(V)); lat=np.clip(np.abs(N[:,0])*1.5-.15,0,1)
    def line(a,b,h,w):
        a,b=np.array(a),np.array(b); u=np.clip(((y-a[0])*(b-a)[0]+(z-a[1])*(b-a)[1])/((b-a)@(b-a)),0,1); q=np.hypot(y-a[0]-u*(b-a)[0],z-a[1]-u*(b-a)[1]); return h*np.exp(-(q/w)**2)
    def blob(c,r,h): return h*np.exp(-((y-c[0])/r[0])**2-((z-c[1])/r[1])**2)
    d+=line((-.22,1.42),(-.44,1.14),.010,.028)+line((-.34,1.50),(-.56,1.17),-.016,.030)+line((-.13,1.36),(-.18,1.02),-.018,.034)+blob((-.28,1.13),(.075,.10),.020)+line((-.33,1.22),(-.36,1.0),-.010,.022)
    d+=line((-.54,1.22),(-.80,1.46),-.013,.022)+line((-.40,1.54),(-.74,1.62),-.008,.030)+blob((-.60,1.46),(.11,.07),.010)+blob((-.47,1.12),(.05,.09),.014)
    rb=sm(y,-.06,.02)*(1-sm(y,.34,.44))*sm(z,.92,1.0)*(1-sm(z,1.24,1.36)); d+=.0022*np.sin((y+.10*(z-1.1))*2*np.pi/.062)*rb
    d+=blob((.49,1.30),(.075,.11),-.009)+blob((.565,1.42),(.040,.040),.018)+line((.46,1.12),(.57,.98),-.012,.028)+blob((.74,1.30),(.11,.10),.012)
    d+=line((.95,1.34),(.94,.98),-.016,.022)+line((.80,1.24),(.85,.92),-.011,.028)+line((.64,1.24),(.68,1.02),-.008,.030)+blob((1.0,1.14),(.045,.12),.010)+blob((.84,.82),(.055,.07),.014)+line((.93,.84),(1.02,.68),-.012,.014)
    d+=blob((-.35,.86),(.035,.085),.012)+line((-.295,.96),(-.29,.70),-.008,.012)+blob((-.29,.53),(.05,.035),.006)
    d+=blob((-.86,1.45),(.060,.055),.010)+line((-.79,1.52),(-.80,1.40),-.010,.014)+line((-.93,1.47),(-1.07,1.42),.007,.011)+line((-.95,1.42),(-1.08,1.37),-.006,.014)+blob((-1.165,1.385),(.016,.018),-.014)
    # legs: cannon, knee/hock, fetlock, pastern, hoof
    g=lambda c,w,h: h*np.exp(-((z-c)/w)**2); lg=1-sm(z,.60,.78); fr=y<0; leg=np.where(fr,g(.505,.050,.0075)+g(.33,.12,-.0075),g(.60,.055,.0060)+g(.36,.13,-.0065))+g(.150,.028,.0085)+g(.092,.022,-.0060)+g(.022,.030,.0075); gro=-.0045*np.exp(-((np.abs(N[:,1])-.35)/.25)**2)*np.exp(-((z-.33)/.12)**2)
    return d*lat*.62+(leg+gro)*lg
def antler_mat():
    m,t,bs,out=mat('antler'); g=t.N.new('ShaderNodeNewGeometry'); tc=t.N.new('ShaderNodeTexCoord'); a=t.add('ShaderNodeAttribute',{'attribute_name':'tipw'}); n=t.noise(35,8,tc.outputs['Object'],rough=.65); c=t.mix((.050,.031,.019),(.17,.115,.072),n); t.set(bs,'Base Color',t.mix(c,(.66,.58,.46),a.outputs['Fac'])); bs.inputs['Roughness'].default_value=.5; bp=t.add('ShaderNodeBump',Strength=.7,Distance=.008,Height=n); t.L.new(bp.outputs[0],bs.inputs['Normal']); return m
GAZE=dict(wolf=(.70,-.70,.05)) # where the open eye points; wolves look more forward than grazers
def eye_mat(iris=(.03,.015,.008),sg=1,name=''):
    m,t,bs,out=mat('eye'); tc=t.N.new('ShaderNodeTexCoord'); ax=np.array(GAZE.get(name,(.86,-.50,.02)))*[sg,1,1]; ax/=np.linalg.norm(ax); d=t.vmath('DOT_PRODUCT',t.vmath('NORMALIZE',tc.outputs['Object']),tuple(ax)); n=t.noise(14,3,tc.outputs['Object']); ic=t.mix(iris,tuple(np.array(iris)*.35),t.ramp(n,.35,.7)); c=t.mix((.05,.032,.025),ic,t.ramp(d,.66,.72)); c=t.mix(c,(.002,.002,.002),t.ramp(d,.925,.94)); c=t.mix(c,(.004,.003,.003),t.math('MULTIPLY',t.ramp(d,.66,.72),t.math('SUBTRACT',1.,t.ramp(d,.72,.78))))
    t.set(bs,'Base Color',c); bs.inputs['Roughness'].default_value=.12; bs.inputs['Coat Weight'].default_value=1; bs.inputs['Coat Roughness'].default_value=.01; bs.inputs['Emission Strength'].default_value=0; return m
EARS=(([118,134,114,98,113,115],[99,100,148,152,136,135,151],[98,99,100,113,114,115,116,118,134,135,136,137,148,149,150,151,152]),([303,281,316,264,315],[265,266,314,318,317],[264,265,266,281,301,302,303,314,315,316,317,318]))
EARK=dict(wolf=(1.95,.62),fox=(1.35,.7),elk=(1.15,.9),deer=(1.72,1.12),mountainlion=(1.05,1.),horse=(1.15,.9))
def ears(P,name):
    if name not in EARK: return P
    k,tp=EARK[name]; P=P.copy()
    for b,t,al in EARS:
        B=P[b].mean(0); ax=P[t].mean(0)-B; ln=np.linalg.norm(ax); ax/=ln; d=P[al]-B; h=d@ax; q=np.clip(h/ln,0,1.3); side=d-h[:,None]*ax; P[al]=B+ax*(h*np.where(h>0,k,1))[:,None]+side*(1-(1-tp)*q)[:,None]
    if name in MUZ: # lengthen and narrow the muzzle ahead of the eyes, in whatever pose the head is
        k,nar=MUZ[name]; e=(P[492]+P[493])/2; w=P[492]-P[493]; w/=np.linalg.norm(w); ax=P[24]-e; ax=ax-(ax@w)*w; ln=np.linalg.norm(ax); ax/=ln; I_=np.where(np.linalg.norm(P[:494]-e,axis=1)<ln*1.35)[0]; d=P[I_]-e; x=d@w; h=d@ax; q=np.clip((h-.18*ln)/(.82*ln),0,1);  P[I_]=P[I_]+ax*(q*(k-1)*ln)[:,None]-w*(x*(1-nar)*q)[:,None]
    return P
NOSE=dict(wolf=(.041,.060,.0245,.009,.0145,.0062),bearBrown=(.070,.084,.037,.012,.024,.0095)) # pad half width, depth, half height, drop, nostril offset, radius
MUZ=dict(wolf=(1.08,.86))
EYECOL=dict(wolf=(.33,.175,.045),fox=(.35,.17,.03),mountainlion=(.32,.26,.10),bearBrown=(.05,.022,.008),bearBlack=(.05,.022,.008),elk=(.035,.016,.007),deer=(.03,.014,.007),horse=(.03,.014,.007),bison=(.02,.01,.006),moose=(.03,.014,.007))
EYEK=dict(wolf=.74,fox=.75,mountainlion=.9,bearBrown=.62,elk=1.12,deer=1.2,horse=1.15,moose=.9)
EYEK['horse']=.98
LID=dict(wolf=(.84,.46,.40,.40),bearBrown=(.72,.52,.46,.12),horse=(.90,.56,.44,.16)) # half width, upper and lower opening, slant
def eyelid(em,name,sg):
    """dark-rimmed upper and lower lid around an almond opening, appended to the unit eyeball"""
    w,hu,hl,sl=LID[name]; ax=np.array(GAZE.get(name,(.86,-.50,.02)))*[sg,1,1]; ax/=np.linalg.norm(ax); f=np.array([0,-1.,0]); f-=f@ax*ax; f/=np.linalg.norm(f); u=np.array([0,0,1.]); u-=u@ax*ax+u@f*f; u/=np.linalg.norm(u)
    m=bpy.data.materials.get('lid')
    if m is None: m,t,bs,out=mat('lid'); bs.inputs['Base Color'].default_value=(.012,.010,.009,1); bs.inputs['Roughness'].default_value=.42
    em.materials.append(m); import bmesh; bm=bmesh.new(); bm.from_mesh(em); K=[(0,1.0),(.0,1.03),(.06,1.055),(.30,1.04),(1.,.90)]; nT=40; rows=[]
    for k,r in K:
        row=[]
        for i in range(nT):
            a=2*np.pi*i/nT; ca,sa=np.cos(a),np.sin(a); x=w*ca; y=(hu if sa>0 else hl)*np.sign(sa)*abs(sa)**1.25-sl*x*.5; X=ca*.985; Y=sa*.985; x=x*(1-k)+X*k; y=y*(1-k)+Y*k; q=min(x*x+y*y,.985); d=x*f+y*u+np.sqrt(1-q)*ax; row.append(bm.verts.new(tuple(d*r)))
        rows.append(row)
    for a,b in zip(rows,rows[1:]):
        for i in range(nT): fc=bm.faces.new((a[i],a[(i+1)%nT],b[(i+1)%nT],b[i])); fc.material_index=1; fc.smooth=True
    bmesh.ops.recalc_face_normals(bm,faces=[q for q in bm.faces if q.material_index==1]); bm.to_mesh(em); bm.free()
class Animal:
    """furred animal; call .pose(PA,PB) with cage verts at shutter open/close (in native units, already posed)"""
    def __init__(s,name,variant=None,strands=120000,rad=1.,sub=2,coll_=None,seed=0,seg=5,length=1.,rest=None,glossy=False):
        s.name=name; d=load(name); s.A=d['verts']; s.T=d['loops'].reshape(-1,3); n=s.A.shape[1]
        if name=='bison': s.rest=s.A[0].copy(); s.rig=None
        else:
            X,_=standing(name); s.rig=leg_rig(X); s.rest=attach_extra(name,X)
        body=s.rest[:494] if n>494 else s.rest; s.sc=SIZE[name]/np.ptp(body[:,1]); R=ears(s.rest,name)*s.sc
        fw_=(R[492]-R[493])*(1,1,0) if name!='bison' else np.array([1.,0,0]); fw_/=np.linalg.norm(fw_); fm_=(R[492]+R[493])/2 if name!='bison' else np.zeros(3); s.lat=lambda p_:(p_-fm_)@fw_; s.fwd=lambda p_:(p_-fm_)@np.array([fw_[1],-fw_[0],0.])  # head-aligned: sideways, forwards
        # bare mask from painted dark parts
        col=d['col']; bare=np.zeros(n); s.eyes=[]
        lum=col.mean(1); dark=(lum<.02)|((col[:,0]>.8)&(col[:,1]<.05))
        if name in('horse',): dark=np.all(np.abs(col-[.22,.11,.09])<.012,axis=1)
        if name in('mountainlion',): dark=np.all(np.abs(col-[.22,.20,.16])<.012,axis=1)
        if name!='bison':
            ctr=R[s.T].mean(1); fi=np.where(dark&(ctr[:,1]<R[:494,1].min()+.10*np.ptp(R[:494,1])))[0]; bare[np.unique(s.T[fi])]=1 if len(fi) else 0
            bare[494:]=0
            for c_,ring,sg in ((492,[484,485,486,487],1),(493,[488,489,490,491],-1)): bare[[c_]+ring]=1; s.eyes.append((np.array([c_]+ring),sg))
        else: s.eyes=[(np.array([478,479,480,481,486]),1)]; q_=[]; mir=R[[478,479,480,481,486]]*[-1,1,1]; s.eyes.append((np.array([int(np.argmin(np.linalg.norm(R-m_,axis=1))) for m_ in mir]),-1))
        s.bare=bare; s.frame=0; s.headv=np.where(R[:494,1]<R[:494,1].min()+.16*np.ptp(R[:494,1]))[0]
        s.M,s.Q,par=subdiv(s.T.tolist(),n,sub); V=s.M@R; s.V=V
        ct=coat(name,variant,R,None,None); ct['dens']=ct['dens']*(1-bare); s.ct=ct; s.disp=None
        if glossy:
            s.disp=1.3*muscles(V,s.normals(V)); lv=np.abs(s.lat(V)); fv=s.fwd(R[24][None])[0]-s.fwd(V); q_=np.sqrt(((fv-.030-.45*(V[:,2]-1.348))/.011)**2+((V[:,2]-1.348)/.021)**2+((lv-.034)/.040)**2); s.disp=s.disp-.017*np.exp(-q_**2)+.0045*np.exp(-((q_-1.55)/.42)**2); dk=.012 if variant=='bay' else .010; k_=1-sm(R[:,2],.42,.72); k_=np.maximum(k_,np.maximum(sm(R[:,1],1.05,1.10),sm(R[:,1],1.0,1.05)*(np.abs(R[:,0])<.07))*(R[:,2]>.7)); k_=np.maximum(k_,.75*(1-sm(R[:,1],-1.20,-1.08)))
            if variant!='grey': ct['col']=ct['col']*(1-k_[:,None])+np.array([dk,dk*.8,dk*.7])*k_[:,None]
            else: ct['col']=ct['col']*(1-.75*k_[:,None])
        if name=='bison': ct['col']=np.tile(pal(.020,.015,.012),(n,1))
        if name in('deer','elk'): # the horse mesh shares this topology, so its anatomy carries over vertex by vertex
            Xh,_=standing('horse'); Rh=Xh[:494]*SIZE['horse']/np.ptp(Xh[:494,1]); Mh=s.M[:,:494]; Vh=Mh@Rh; dh=muscles(Vh,s.normals(Vh)); hw=np.asarray(s.M@ct['head']); s.disp=dh*(1.05 if name=='deer' else 1.45)*(1-.85*np.clip(hw,0,1)); nz_=s.normals(Vh)[:,2]; body_=(np.arange(len(V))>=0)*(1-np.clip(np.asarray(s.M[:,494:].sum(1)).ravel(),0,1) if n>494 else 1); s.disp=s.disp*body_
            if name=='deer': s.disp=s.disp-(.0075+.0085*(Vh[:,1]>.2))*(1-sm(Vh[:,2],.66,.86))*sm(Vh[:,2],.10,.18)*body_
            s.hz=Vh[:,2]
            if name=='elk': lw=(1-sm(Vh[:,2],.74,.96))*sm(Vh[:,2],.09,.16); s.disp=s.disp-.021*lw*body_-.055*np.exp(-((Vh[:,1]-.42)/.22)**2)*np.clip(-nz_*1.4,0,1)*(Vh[:,2]>.78)*(Vh[:,2]<1.15)*body_
        s.cut=np.zeros(n)
        if name=='horse': # tail below the dock and mane are grown as hair, not modelled
            dock={33,289,290,123,124,285,119,34,458,457,459}; adj={}
            for t_ in s.T.tolist():
                for a_ in t_: adj.setdefault(a_,set()).update(t_)
            seen={36}; st_=[36]
            while st_:
                for b_ in adj[st_.pop()]:
                    if b_ not in seen and b_ not in dock: seen.add(b_); st_.append(b_)
            if len(seen)<90: s.cut[list(seen)]=1
            ct['dens']=ct['dens']*(1-s.cut)
        if name in NOSE: # leather pad with comma nostrils and a central groove
            pw,pd,ph_,dz,nx,nr=NOSE[name]; t0=R[24]*[0,1,1]; lv=s.lat(V); fv=s.fwd(V); f0=s.fwd(t0[None])[0]; ct['dens'][:494]=np.where((s.fwd(R[:494])>f0-2.6*pd),1.,ct['dens'][:494]); s.wn=np.sqrt((lv/pw)**2+((fv-f0)/pd)**2+((V[:,2]-t0[2]+dz)/ph_)**2)
            q1=np.sqrt(((np.abs(lv)-nx)/nr)**2+((V[:,2]-t0[2]+dz*1.18+.25*(np.abs(lv)-nx))/(nr*.81))**2)+50*np.maximum(f0-fv-.65*pd,0); s.disp=nr/.0062*(-.0085*np.exp(-q1**2)+.0007*np.exp(-((q1-1.6)/.4)**2)-.0022*np.exp(-(lv/(nr*.355))**2)*(V[:,2]<t0[2]-.004)*(fv>f0-.9*pd))
        # finer variation
        s.nq=q_ if glossy else None
        vc=s.M@ct['col']; s.dens=np.asarray(s.M@ct['dens'])*(1 if s.nq is None else sm(s.nq,.9,1.3))*(sm(s.wn,.92,1.12) if name in NOSE else 1); Lv=s.M@ct['L']; layv=s.M@ct['lay']; Dv=s.M@ct['dir']; hv=s.M@ct['head']
        rng=np.random.default_rng(seed); 
        s.coll=coll_ or SC.collection
        me=mesh(name,V,s.Q if s.cut.sum()==0 else s.Q[(s.M@s.cut)[s.Q].min(1)<.93],coat_mat(variant=='grey') if glossy else skin_mat()); s.ob=link(bpy.data.objects.new(name,me),s.coll); attr(me,'col','FLOAT_COLOR','POINT',np.c_[vc,np.ones(len(vc))]); attr(me,'bare','FLOAT','POINT',np.maximum(1-np.clip(s.dens,0,1),np.asarray(s.M@bare))); attr(me,'rest','FLOAT_VECTOR','POINT',V); 
        if n>494 and name!='bison':
            me.materials.append(antler_mat()); ex=np.asarray(s.M[:,494:].sum(1)).ravel(); mi=(ex[s.Q].mean(1)>.6).astype('i4'); me.polygons.foreach_set('material_index',mi); hz=V[:,2]; b=hz[ex>.9]; from_head=np.linalg.norm(V-V[ex>.9][np.argmin(hz[ex>.9])],axis=1); attr(me,'tipw','FLOAT','POINT',sm(from_head,.55*from_head[ex>.9].max(),1.0*from_head[ex>.9].max())*(ex>.5))
        attr(me,'pA','FLOAT_VECTOR','POINT',V); attr(me,'pB','FLOAT_VECTOR','POINT',V); shutter(s.ob)
        # eyes
        s.eo=[]
        for V_,sg in s.eyes:
            import bmesh; bm=bmesh.new(); bmesh.ops.create_uvsphere(bm,u_segments=20,v_segments=12,radius=1); em_=bpy.data.meshes.new('eye'); bm.to_mesh(em_); bm.free(); em_.shade_smooth(); em_.materials.append(eye_mat(EYECOL.get(name,(.03,.015,.008)),sg,name)); (eyelid(em_,name,sg) if name in LID else None); o=link(bpy.data.objects.new('eye',em_),s.coll); r=(EYEK.get(name,1.)*.95*np.linalg.norm(R[V_]-R[V_].mean(0),axis=1).max() if name!='bison' else .034); s.eo.append((o,V_,r))
        # ---- strands
        Q=s.Q; e1=V[Q[:,1]]-V[Q[:,0]]; e2=V[Q[:,3]]-V[Q[:,0]]; ar=np.linalg.norm(np.cross(V[Q[:,2]]-V[Q[:,0]],V[Q[:,3]]-V[Q[:,1]]),axis=1)/2
        w=ar*np.clip(s.dens[Q].mean(1),0,1)*(1+2.5*np.clip(hv[Q].mean(1),0,1)); f=rng.choice(len(Q),strands,p=w/w.sum()); u=rng.random(strands); v=rng.random(strands)
        s.f=f; s.bw=np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],1).astype('f4'); q=Q[f]
        s.q=q; N=s.normals(V); s.ip=lambda A: np.einsum('ij,ijk->ik',s.bw,A[q]); ip1=lambda A: np.einsum('ij,ij->i',s.bw,A[q])
        root=s.ip(V); nn=s.ip(N); nn/=np.linalg.norm(nn,axis=1,keepdims=True); D=s.ip(Dv)
        # flow noise
        ph=rng.random(12)*6.28; def_=lambda k,i: np.sin(root@(np.array([[3.1,1.7,2.3],[-2.2,3.3,1.1],[1.3,-2.7,3.9]][i%3])*k)+ph[i]); wob=.22*(def_(2,0)+def_(4,1)*.7+def_(8,2)*.5)
        D=D+np.stack([wob*0,wob*.35,wob*.55],1)+rng.normal(0,.10,(strands,3)); 
        # material frame: T1 = quad edge dir (deforms), T2 = N x T1
        T1=V[q[:,1]]-V[q[:,0]]; T1-= (T1*nn).sum(1,keepdims=True)*nn; T1/=np.linalg.norm(T1,axis=1,keepdims=True)+1e-9; T2=np.cross(nn,T1)
        dt=D-(D*nn).sum(1,keepdims=True)*nn; dt/=np.linalg.norm(dt,axis=1,keepdims=True)+1e-9
        L=ip1(Lv)*length*rng.lognormal(0,.18,strands)*np.where(rng.random(strands)<.06,1.35,1); lay=np.clip(ip1(layv)+rng.normal(0,.05,strands),0,.99); lay=np.where((hv[q]*s.bw).sum(1)>.5,np.maximum(lay,.9),lay)
        if name in NOSE: L=L*(.22+.78*sm(ip1(s.wn),1.0,2.6))
        s.seg=seg; t_=np.linspace(0,1,seg); wool=np.zeros(strands)
        if name=='bison': # laid out from photographs: sleek dark quarters, curly ochre cape with a crisp rear edge, black bonnet, beard and foreleg chaps
            AZ=s.A*s.sc; g0=AZ[:,:,2].min(); zm=ip1(s.M@(AZ[:,:,2].min(0)-g0)); ym=ip1(s.M@AZ[:,:,1].mean(0)); y_,z_=root[:,1],root[:,2]; hd=np.clip(np.einsum('ij,ij->i',s.bw,hv[q]),0,1); hd=np.maximum(hd,1-sm(y_+.10*np.clip(z_-1.0,-.4,.4)+.05*np.sin(z_*11)+rng.normal(0,.035,strands),-.56,-.30))
            nz=.045*(np.sin(z_*19+3*root[:,0]*4)+np.sin(z_*43+1.3))*.5+rng.normal(0,.012,strands); cape=1-sm(y_+nz+.16*(z_-1.1),.50,.56); leg=1-sm(zm,.62,.74); fl=leg*(ym<.6); hl=leg*(ym>=.6); cape=cape*(1-hl)*(1-hd)
            tail_=(y_>1.52)&(z_>1.05); chap=fl*sm(zm,.34,.46); shank=np.maximum(hl*(1-sm(zm,.5,.6)),fl*(1-sm(zm,.30,.40)))
            L_=.017+0*L; L_=lerp1(L_,.070+.040*sm(z_,1.25,1.6),cape*(1-fl)); L_=lerp1(L_,.135,chap); L_=lerp1(L_,.011,shank); poll=sm(z_,1.08,1.20); muz=(1-sm(z_,.66,.80))*(1-sm(y_,-.82,-.72)); L_=lerp1(L_,.055+.070*poll,hd); L_=lerp1(L_,.010,hd*muz); brd=hd*(1-sm(z_,.60,.72))*sm(y_,-.84,-.76); L_=lerp1(L_,.215,brd); L_=np.where(tail_&(y_>1.80),.16,L_); fc_=hd*(1-sm(y_,-1.0,-.86))*(1-poll)*(1-muz); L_=lerp1(L_,.026,fc_)
            L=L_*rng.lognormal(0,.20,strands); lay=.93-.40*cape-.38*chap-.25*hd*(1-muz)-.42*hd*poll; lay=np.clip(lay+rng.normal(0,.05,strands),.05,.97); wool=np.clip(cape*(1-fl)+.55*hd*(1-muz)*(1-brd)+.35*chap,0,1)
            D2=np.tile([0,.55,-.83],(strands,1)); D2=np.where((hd>.5)[:,None],np.tile([0,.35,-.94],(strands,1)),D2); D2=np.where(((hd>.5)&(poll>.4))[:,None],np.stack([1.2*np.sign(root[:,0])*np.abs(root[:,0])/.2,-.25+0*y_,.55+0*y_],1),D2); D2=np.where((leg>.5)[:,None],np.tile([0,.12,-1.],(strands,1)),D2); D2=np.where((tail_)[:,None],np.tile([0,.95,-.3],(strands,1)),D2)
            D2=D2+np.stack([wob*0,wob*.5,wob*.6],1)+rng.normal(0,.13,(strands,3)); dt=D2-(D2*nn).sum(1,keepdims=True)*nn; dt/=np.linalg.norm(dt,axis=1,keepdims=True)+1e-9
            BC=dict(cape=cape,chap=chap,hd=hd,leg=leg,shank=shank,fl=fl,tail=tail_,zm=zm,muz=muz,poll=poll)
        ang0=np.arccos(lay*.80); # lift at root
        P=np.zeros((strands,seg,3)); 
        a=ang0[:,None]*(1-.75*t_[None,:]**.8)  # angle to surface decreases => curves down
        step=(L/(seg-1))[:,None]; P[:,1:]=np.cumsum((np.cos(a)[:,:-1,None]*dt[:,None,:]+np.sin(a)[:,:-1,None]*nn[:,None,:])*step[:,:,None],1)
        # clumps
        ng=max(strands//22,10); g=rng.choice(strands,ng,replace=False); idx=cKDTree(root[g]).query(root)[1]; off=(P[g][idx]+root[g][idx][:,None]-root[:,None]); far=np.linalg.norm(root[g][idx]-root,axis=1)<(.55*L+.004)
        cl=(.55*far*np.clip((L-.008)/.02,0,1)*rng.uniform(.5,1.,strands))[:,None]*t_[None,:]**1.6; P=P*(1-cl[:,:,None])+off*cl[:,:,None]
        if wool.max()>0: # curls: tight locks about two centimetres across that share a phase
            g=rng.choice(strands,9000,replace=False); d2,i2=cKDTree(root[g]).query(root); off=(P[g][i2]+root[g][i2][:,None]-root[:,None]); cl=(.72*wool*(d2<.05))[:,None]*t_[None,:]**1.3; P=P*(1-cl[:,:,None])+off*cl[:,:,None]
            ph_=rng.uniform(0,6.283,9000)[i2]+rng.normal(0,.5,strands); tn=rng.uniform(1.1,2.2,9000)[i2]; am=(.0105*wool*np.clip(L/.07,0,1.3))[:,None]*np.minimum(1,t_[None,:]*2.2); th=ph_[:,None]+6.283*tn[:,None]*t_[None,:]; side=np.cross(nn,dt); P+=(am*np.cos(th))[:,:,None]*side[:,None]+(am*np.sin(th))[:,:,None]*(nn*.7+dt*.5)[:,None]
        fr=rng.normal(0,1,(strands,seg,3))*(L*.035)[:,None,None]*t_[None,:,None]; P+=fr
        s.loc=np.stack([np.einsum('ijk,ik->ij',P,T1),np.einsum('ijk,ik->ij',P,T2),np.einsum('ijk,ik->ij',P,nn)],2).astype('f4')
        c=np.einsum('ij,ijk->ik',s.bw,vc[q]); c=c*rng.lognormal(0,.09 if name=='horse' else .20,(strands,1))*(1+.10*rng.normal(0,1,(strands,3))*.5)*(1+(.10 if name=='horse' else .25)*wob[:,None]); tipc=None
        fringe=(.22+.78*sm(ip1(s.wn),1.0,1.9)) if name in NOSE else None # dark hair where the muzzle meets the leather
        if name=='deer': bd=rng.random(strands); c[bd<.22]*=.42; c[bd>.86]=c[bd>.86]*1.55+.02
        if name=='horse':
            y_,z_=root[:,1],root[:,2]; g_=np.random.default_rng(3+seed); ctrs=root[g_.choice(strands,900,replace=False)]; dd=cKDTree(ctrs).query(root,2)[0]; ring=sm(dd[:,1]-dd[:,0],.0,.030); body_=sm(z_,.85,1.0)*sm(y_,-.45,-.2); dap={'grey':.75,'buckskin':.16,'bay':.10,'black':.12}.get(variant or 'bay',.1); c=c*(1-dap*(1-ring)*body_)[:,None]*(1+dap*.45*ring*body_)[:,None]
            top=sm(z_,1.25,1.5)*sm(y_,-.3,0); c=c*(1-.22*top)[:,None]; low=1-sm(z_,.95,1.15); c=lerp(c,c*1.15+.004,low*.3*(z_>.75)); du=(1-sm(z_,.05,.45))*rng.uniform(0,1,strands)**2; blk=(1-sm(z_+.03*np.sin(y_*9)+rng.normal(0,.02,strands),.50,.72)); c=lerp(c,pal(.011,.008,.007),blk*(.93 if variant!='grey' else .6)); c=lerp(c,pal(.17,.125,.08),du*.14)
            dq=ip1(s.disp); lo_=cKDTree(root[::40]).query(root,k=24)[1]; dl=dq[::40][lo_].mean(1); rel=(dq-dl)/(np.std(dq-dl)+1e-9); c=c*np.exp(np.clip(rel,-2.5,2)*.13)[:,None]; fl_=sm(z_,.72,.90)*(1-sm(z_,1.05,1.2)); c=c*(1-.18*fl_)[:,None]
            if variant in(None,'bay'): sock=((y_>.55)&(root[:,0]<.02)&(z_<.30+.02*np.sin(root[:,1]*60))); c[sock]=pal(.62,.58,.52)*rng.lognormal(0,.1,(int(sock.sum()),1))
        if name=='wolf': # grey wolf from photographs: pale banded hairs with dark tips, tan legs and ear backs, white cheeks and chin, grizzled forehead
            y0=R[:494,1].min(); y_,z_=root[:,1],root[:,2]; yy=y_-y0; eg=R[492,1]-y0; yy=np.where(yy<eg,yy*.149/eg,yy-eg+.149); ax_=np.abs(s.lat(root)); hw=np.clip(np.einsum('ij,ij->i',s.bw,hv[q]),0,1); jt=rng.normal(0,.022,strands); wv=.012*np.sin(y_*23+z_*9)+.010*np.sin(y_*11-z_*31+2); one=lambda *v: np.tile(pal(*v),(strands,1)); ez=R[492,2]; up=z_-ez
            tz_=np.interp(y_,[y0+.30,y0+.45,0,.45],[.80,.76,.72,.72]); dor=sm(z_+jt+wv,tz_-.20,tz_+.01); bel=1-sm(z_+jt+wv,.42,.55); leg_=1-sm(z_,.36,.46); fore=(y_<0)
            c=one(.235,.200,.160); c=lerp(c,pal(.150,.128,.106),dor*.75); c=lerp(c,pal(.46,.405,.325),bel*.85); c=lerp(c,pal(.37,.290,.205),leg_*.8); inn=leg_*sm(nn[:,0]*-np.sign(root[:,0]),.0,.5); c=lerp(c,pal(.52,.47,.39),inn*.8)
            shl=sm(z_+wv,.44,.56)*(1-sm(z_+wv,.60,.70))*np.exp(-((y_+.20)/.13)**2); c=lerp(c,pal(.42,.37,.30),shl*.6); pt=np.clip(.30+.55*dor-.30*bel-.35*shl-.3*leg_,0,1)
            ln=np.interp(yy,[0,.05,.15,.22,.34,.45],[.628,.640,.676,.668,.640,.600]); ck=(1-sm(z_+jt*.35+wv*.4,ln-.012,ln+.022)); fh=sm(up+jt*.25,.0,.05)*sm(yy,.10,.17); mzb=(1-sm(yy+jt*.4,.10,.17))*(1-ck); earb=sm(z_,.80,.835)*(yy>.18)*(yy<.36)*(ax_>.045)
            hc=one(.215,.178,.138); hc=lerp(hc,pal(.150,.122,.098),fh*.7); hc=lerp(hc,pal(.215,.155,.104),mzb*.8); brg=mzb*np.exp(-(ax_/.020)**2); hc=lerp(hc,pal(.105,.078,.058),brg*.65); hc=lerp(hc,pal(.50,.45,.38),ck*.9)
            sp=np.exp(-((yy-.150)/.020)**2-((up-.034)/.013)**2)*(ax_>.018); hc=lerp(hc,pal(.42,.36,.285),sp*.65); de=np.minimum(np.linalg.norm(root-R[492],axis=1),np.linalg.norm(root-R[493],axis=1)); tear=np.exp(-(((up+.55*(.140-yy))/.0075)**2))*sm(.150-yy,-.005,.01)*sm(yy,.095,.115); hc=lerp(hc,pal(.045,.036,.030),np.clip(tear*.75+1.0*(1-sm(de+jt*.1,.019,.031)),0,1)*.85)
            hc=lerp(hc,pal(.235,.150,.090),earb*.8); lipn=(1-sm(yy+jt*.15,.012,.034)); hc=lerp(hc,pal(.040,.033,.029),lipn*(1-ck)*.7); c=lerp(c,hc,sm(hw,.30,.75)); c=c*rng.lognormal(0,.17,(strands,1))*(1+.16*wob[:,None])
            hh=sm(hw,.30,.75); pt=pt*(1-hh)+hh*np.clip(.34+.32*fh-.34*ck-.20*mzb,0.02,1); dk_=rng.random(strands)<pt; tipc=np.where(dk_[:,None],c*.12+.006,c*rng.uniform(.95,1.35,(strands,1))); tl=(y_>.60)&(rng.random(strands)<.55); tipc[tl]=.012; c[y_>.86]*=.25; tipc[y_>.86]=.010
        if name=='bearBrown': # grizzly from photographs: chocolate legs, straw-tipped hump, back and cheeks, tan muzzle, dark eye surround
            y0=R[:494,1].min(); y_,z_=root[:,1],root[:,2]; yy=y_-y0; ax_=np.abs(s.lat(root)); hw=np.clip(np.einsum('ij,ij->i',s.bw,hv[q]),0,1); jt=rng.normal(0,.03,strands); wv=.03*np.sin(y_*9+z_*5)+.025*np.sin(y_*4.3-z_*13+2); one=lambda *v: np.tile(pal(*v),(strands,1)); up=z_-R[492,2]
            top=sm(z_+jt+wv,.85,1.22); legd=1-sm(z_+jt+wv,.50,.82); c=one(.088,.050,.029); c=lerp(c,pal(.125,.074,.043),top*.7); c=lerp(c,pal(.026,.016,.011),legd*.92); hh=sm(hw,.25,.7); shd=np.exp(-((y_+.45)/.30)**2)*top
            mz=1-sm(yy+jt*.5,.12,.235); hc=one(.118,.071,.043); hc=lerp(hc,pal(.205,.140,.090),mz*.9); und=1-sm(up+jt*.4,-.235,-.15); hc=lerp(hc,pal(.070,.042,.027),und*.6); de=np.minimum(np.linalg.norm(root-R[492],axis=1),np.linalg.norm(root-R[493],axis=1)); hc=lerp(hc,pal(.038,.024,.016),(1-sm(de+jt*.15,.045,.095))*.85); earb=sm(up,.075,.10)*(yy>.36)*(yy<.62)*(ax_>.13); hc=lerp(hc,pal(.060,.036,.024),earb*.7); hc=lerp(hc,pal(.030,.022,.018),(1-sm(ip1(s.wn)+jt*2,1.0,1.45)))
            c=lerp(c,hc,hh); c=c*rng.lognormal(0,.20,(strands,1))*(1+.22*wob[:,None]); pt=np.clip(.10+.42*top+.30*shd-.25*legd,.02,.85)*(1-hh)+hh*np.clip(.40+.15*sm(yy,.2,.4)-.38*mz-.3*und,.03,1); gt=rng.random(strands)<pt; tipc=np.where(gt[:,None],pal(.36,.255,.155)*rng.lognormal(0,.25,(strands,1)),c*1.15)
        if name=='bison': # near-black head and bonnet, dark shanks and hooves, sun-bleached cape
            b_=BC; z_=root[:,2]; k=rng.lognormal(0,.22,(strands,1)); c=np.tile(pal(.062,.041,.027),(strands,1)); c=lerp(c,pal(.040,.027,.019),1-sm(z_,.75,1.15)); c=lerp(c,lerp(np.tile(pal(.115,.066,.034),(strands,1)),pal(.235,.150,.080),sm(z_,1.0,1.55)),b_['cape']*(1-b_['fl'])); c=lerp(c,pal(.030,.019,.013),b_['chap']); c=lerp(c,pal(.020,.014,.011),b_['shank']); c=lerp(c,pal(.024,.016,.012),b_['hd']); c=lerp(c,pal(.040,.026,.017),b_['hd']*b_['poll']*.7); c=lerp(c,pal(.020,.017,.016),b_['hd']*b_['muz']); c=np.where((b_['tail']&(root[:,1]>1.72))[:,None],pal(.018,.013,.011),c)*k*(1+.25*wob[:,None]); c[(rng.random(strands)<.20)&(b_['cape']>.5)]*=1.55; c[b_['zm']<.085+rng.normal(0,.006,strands)]=pal(.012,.010,.009)
            ec=[R[v_].mean(0) for v_,_ in s.eyes]; de=np.min([np.linalg.norm(root-e_,axis=1) for e_ in ec],0); P[de<.040]*=.10; c[de<.060]*=.45; P[(de<.080)&(de>=.040)]*=.30
            s.loc=np.stack([np.einsum('ijk,ik->ij',P,T1),np.einsum('ijk,ik->ij',P,T2),np.einsum('ijk,ik->ij',P,nn)],2).astype('f4')
        if name=='elk': # pale eye ring and chin, black nose, grizzled flank
            y0=R[:494,1].min(); yy=root[:,1]-y0; hs=np.einsum('ij,ij->i',s.bw,hv[q])>.5; er=np.linalg.norm(R[484]-R[492]); de=np.minimum(np.linalg.norm(root-R[492],axis=1),np.linalg.norm(root-R[493],axis=1)); jt=rng.normal(0,.003,strands); zc=np.interp(root[:,1],[y0,y0+.42],[R[:494][R[:494,1]<y0+.05,2].mean(),R[492,2]]); up=root[:,2]-zc
            chin=hs&(yy<.20)&(up<-.045+jt); c[chin]=c[chin]*.4+pal(.24,.18,.12); ring=(de+jt>er*1.4)&(de+jt<er*2.0); c[ring]=c[ring]*.5+pal(.15,.105,.07); c[hs&(yy+jt<.045)]=pal(.016,.013,.012); sd_=(~hs)&(rng.random(strands)<.30); c[sd_]*=.42; sl_=(~hs)&(rng.random(strands)<.20); c[sl_]=c[sl_]*1.25+pal(.05,.042,.032)
        if name=='deer': # face: dark forehead and nose bridge, white eye ring, muzzle band and chin, black nose
            y0=R[:494,1].min(); yy=root[:,1]-y0; hs=np.einsum('ij,ij->i',s.bw,hv[q])>.5; er=np.linalg.norm(R[484]-R[492]); de=np.minimum(np.linalg.norm(root-R[492],axis=1),np.linalg.norm(root-R[493],axis=1)); jt=rng.normal(0,.0025,strands)
            zc=np.interp(root[:,1],[y0,y0+.32],[R[:494][R[:494,1]<y0+.04,2].mean(),R[492,2]]); up=root[:,2]-zc; br=hs&(yy>.03)&(up>.012)&(np.abs(root[:,0])<.030); c[br]=c[br]*.50; fo=hs&(up>.030)&(yy>.12); c[fo]*=.72
            so=lambda p_: rng.random(strands)<np.clip(p_,0,1); j3=.006*np.sin(root[:,1]*55+root[:,2]*37)
            cw=sm(-up+j3,.020,.044)*(1-sm(yy+j3,.125,.215)); c=np.where((hs&so(cw*.85))[:,None],pal(.50,.44,.36)*rng.lognormal(0,.2,(strands,1)),c); mb=np.exp(-((yy+j3*.4-.041)/.0085)**2)*sm(np.abs(root[:,0]),.004,.012); c=np.where((hs&so(mb*.85))[:,None],pal(.50,.45,.38)*rng.lognormal(0,.2,(strands,1)),c); eb=np.exp(-((yy+j3*.4-.066)/.010)**2)*sm(-up,-.02,.0); c=np.where((hs&so(eb*.6))[:,None],pal(.060,.040,.028),c)
            rw=np.exp(-((de/er-1.72)/.26)**2)*(.35+.65*sm(np.abs(root[:,2]-R[492,2]),.004,.014)); c=np.where(so(rw*.75)[:,None],pal(.36,.31,.25)*rng.lognormal(0,.2,(strands,1)),c); dk_=de+jt<=er*1.42; c[dk_]=pal(.022,.015,.012); td=hs&(np.abs(root[:,0])>.02)&(yy>.105)&(yy<.150)&(np.abs(up+.004-(yy-.150)*.35)<.0045)&False; c[td]=pal(.035,.024,.018); ns_=hs&(yy+jt<.026); c[ns_]=pal(.012,.010,.010)
            gz=(~hs)&(rng.random(strands)<.30); c[gz]=c[gz]*.35+pal(.030,.024,.020); g3=(~hs)&(rng.random(strands)<.22); c[g3]=c[g3]*.75+pal(.10,.080,.058)
        if name in('deer','elk'): hz_=ip1(s.hz)+rng.normal(0,.006,strands); c[hz_<.075]=pal(.013,.011,.010); fk=(hz_>=.075)&(hz_<.19); c[fk]*=.70
        if name in('horse','deer','elk','bison','bearBrown'): # streaky coat variation, a centimetre across and several long, following the lie of the hair
            g2=np.random.default_rng(11+seed); st_=0
            for lam,am in((.020,.55),(.045,.6),(.12,.55)):
                ct_=g2.uniform(root.min(0),root.max(0),(int(9/(lam*lam*3.2)),3)); w3=np.array([1.,.38,.8]); val=g2.normal(0,1,len(ct_)); dd,ii=cKDTree(ct_*w3).query(root*w3,4); ww=np.exp(-(dd/(lam*.8))**2)+1e-9; st_=st_+am*(ww*val[ii]).sum(1)/ww.sum(1)
            c=c*np.exp((.12 if name=='horse' else .20)*st_)[:,None]; tipc=None if tipc is None else tipc*np.exp(.20*st_)[:,None]
        if fringe is not None: c=c*fringe[:,None]; tipc=None if tipc is None else tipc*fringe[:,None]
        c=np.clip(c,.002,.95)
        cu=bpy.data.hair_curves.new(name+'_fur'); cu.add_curves([seg]*strands); r0=(.00016+.0011*np.clip(L,0,.12)/.12*.25)*rad*np.sqrt(120000/strands)*2.0
        prof=np.array([1,1,.9,.65,.12]) if seg==5 else np.interp(t_,[0,.5,1],[1,.9,.12])
        cu.points.foreach_set('radius',(r0[:,None]*prof[None]).astype('f4').ravel()); attr(cu,'col','FLOAT_COLOR','CURVE',np.c_[c,np.ones(strands)]); tipc=c if tipc is None else np.clip(tipc,.002,.95); attr(cu,'tip','FLOAT_COLOR','CURVE',np.c_[tipc,np.ones(strands)]); cu.materials.append(hair_mat(.9,.30) if name=='horse' else hair_mat()); s.cu=cu; s.co=link(bpy.data.objects.new(name+'_fur',cu),s.coll); shutter(s.co)
        s.extra=[]; s.time=0.; s.pose(s.rest,s.rest)
    def up_(s,X): return np.array([0,0,1.])
    def normals(s,V):
        Q=s.Q; fn=np.cross(V[Q[:,2]]-V[Q[:,0]],V[Q[:,3]]-V[Q[:,1]]); N=np.zeros_like(V)
        for a in range(3): N[:,a]=sum(np.bincount(Q[:,k],fn[:,a],len(V)) for k in range(4))
        return N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-12)
    def strands_at(s,V):
        N=s.normals(V); q=s.q; root=s.ip(V); nn=s.ip(N); nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9; T1=V[q[:,1]]-V[q[:,0]]; T1-=(T1*nn).sum(1,keepdims=True)*nn; T1/=np.linalg.norm(T1,axis=1,keepdims=True)+1e-9; T2=np.cross(nn,T1)
        return root[:,None]+s.loc[:,:,0:1]*T1[:,None]+s.loc[:,:,1:2]*T2[:,None]+s.loc[:,:,2:3]*nn[:,None]
    def pose(s,PA,PB):
        for nm,P in (('pA',PA),('pB',PB)):
            V=s.M@(ears(P,s.name)*s.sc); V=V if s.disp is None else V+s.normals(V)*s.disp[:,None]; attr(s.ob.data,nm,'FLOAT_VECTOR','POINT',V); H=s.strands_at(V).astype('f4'); attr(s.cu,nm,'FLOAT_VECTOR','POINT',H)
            if nm=='pB': s.ob.data.vertices.foreach_set('co',V.astype('f4').ravel()); s.cu.position_data.foreach_set('vector',H.ravel())
        for o,V_,r in s.eo:
            o.scale=(r,)*3; L_=[]
            Rr,_t=rigid(s.rest[s.headv],PA[s.headv]); from mathutils import Matrix; o.rotation_euler=Matrix(Rr.tolist()).to_euler()
            for P in (PA,PB):
                X=P*s.sc; c=X[V_].mean(0); hd=X[s.headv].mean(0); d=hd-c; d/=np.linalg.norm(d)+1e-9; L_.append(c+d*r*((.52 if s.name=='wolf' else .72 if s.name=='fox' else .70 if s.name in('deer','horse','elk') else .5) if s.name!='bison' else -.22))
            m_=(L_[0]+L_[1])/2; v_=(L_[1]-L_[0])*2; o.animation_data_clear()
            for q_ in(-1,1): o.location=m_+q_*v_; o.keyframe_insert('location',frame=SC.frame_current_final_+q_ if hasattr(SC,'frame_current_final_') else s.frame+q_)
        s.PA,s.PB=PA,PB
        for fn in s.extra: fn(s,PA,PB)
        s.ob.data.update_tag(); s.cu.update_tag(); s.ob.data.update()
def rigid(src,dst):
    cs,cd=src.mean(0),dst.mean(0); U,_,Vt=np.linalg.svd((src-cs).T@(dst-cd)); R=(U@np.diag([1,1,np.sign(np.linalg.det(U@Vt))])@Vt).T; return R,cd-R@cs
# ---------- world ----------
def sky(sunaz,sunel,strength=.1,disc=False,dust=1.5,alt=1500,sunscale=None,tint=None,ozone=1.):
    """sunaz: degrees clockwise from +Y"""
    w=bpy.data.worlds.new('w'); SC.world=w; w.use_nodes=True; t=NT(w.node_tree); bg=t.N['Background']; k=t.N.new('ShaderNodeTexSky'); k.sky_type='MULTIPLE_SCATTERING'; k.sun_elevation=math.radians(sunel); k.sun_rotation=math.radians(sunaz); k.sun_disc=disc; k.altitude=alt; k.aerosol_density=dust; k.ozone_density=ozone
    c=k.outputs[0]
    if tint: c=t.mix(c,tint,1.,'MULTIPLY')
    t.set(bg,'Color',c); bg.inputs[1].default_value=strength; w.cycles.sampling_method='AUTOMATIC'; return w,t,k,bg
def sun(az,el,energy,color=(1,.8,.6),angle=.6):
    l=bpy.data.lights.new('sun','SUN'); l.energy=energy; l.color=color; l.angle=math.radians(angle); o=link(bpy.data.objects.new('sun',l)); o.rotation_euler=(math.pi/2-math.radians(el),0,math.pi-math.radians(az)); return o
def camera(loc,target,lens,fstop=2.8,focus=None):
    cd=bpy.data.cameras.new('cam'); o=link(bpy.data.objects.new('cam',cd)); SC.camera=o; cd.lens=lens; cd.sensor_width=36; cd.clip_end=5000; cd.clip_start=.05; cd.dof.use_dof=fstop is not None; cd.dof.aperture_fstop=fstop or 8; cd.dof.aperture_blades=0; aim(o,loc,target); cd.dof.focus_distance=focus or np.linalg.norm(np.subtract(target,loc)); return o
def aim(o,loc,target,roll=0):
    from mathutils import Vector
    d=Vector(target)-Vector(loc); q=d.to_track_quat('-Z','Y'); o.location=loc; e=q.to_euler(); o.rotation_euler=e
def key_cam(o,fA,locA,tgA,fB,locB,tgB,frame):
    """set linear motion across shutter via keyframes at frame-1, frame+1"""
    pass
# ---------- vegetation ----------
def blade_mesh(name,nb,h,w,spread,rng,bend=.5,segs=4,m=None,seedheads=0.):
    V=[];F=[];C=[];
    for i in range(nb):
        a=rng.random()*6.283; r=spread*math.sqrt(rng.random()); x,y=r*math.cos(rng.random()*6.283),r*math.sin(rng.random()*6.283); hh=h*rng.uniform(.45,1.1); ww=w*rng.uniform(.7,1.3); b=bend*rng.uniform(.3,1.6); lean=rng.normal(0,.12); c=rng.random(); fold=rng.uniform(-.5,.5)
        d=np.array([math.cos(a),math.sin(a)]); p=np.array([-d[1],d[0]]); base=len(V)
        for k in range(segs+1):
            t=k/segs; ang=lean+b*t**1.5; X=hh*(np.sin(ang)*t); Z=hh*t*math.cos(ang*.8); wd=ww*(1-t**2.2)*(.6+.4*min(1,t*4)); ce=np.array([x,y])+d*X; q=p*math.cos(fold*t)+d*math.sin(fold*t)*.7
            for sg in(-1,1): V.append((ce[0]+sg*q[0]*wd/2,ce[1]+sg*q[1]*wd/2,Z)); C.append((t,c))
        for k in range(segs): j=base+2*k; F.append((j,j+1,j+3,j+2))
        if rng.random()<seedheads:
            tip=np.array(V[-1]); 
            for q_ in range(9):
                bb=len(V); z0=tip[2]-hh*.02*q_*1.5; s_=ww*1.1; a2=rng.random()*6.28; dd=np.array([math.cos(a2),math.sin(a2),.9])*hh*.035; c0=np.array([tip[0]-d[0]*q_*hh*.012,tip[1]-d[1]*q_*hh*.012,z0]); 
                for o_ in ((0,0,0),(p[0]*s_,p[1]*s_,0),tuple(dd)): V.append(tuple(c0+np.array(o_))); C.append((1.3,c))
                F.append((bb,bb+1,bb+2))
    me=mesh(name,V,F,m,smooth=False); C=np.array(C); attr(me,'t','FLOAT','POINT',C[:,0]); attr(me,'rnd','FLOAT','POINT',C[:,1]); return me
def grass_mat(root,mid,tip,trans=.45,rough=.45,var=.35):
    m,t,bs,out=mat('grass'); a=t.add('ShaderNodeAttribute',{'attribute_name':'t'}).outputs['Fac']; r=t.add('ShaderNodeAttribute',{'attribute_name':'rnd'}).outputs['Fac']; oi=t.N.new('ShaderNodeObjectInfo'); 
    c=t.mix(root,mid,t.ramp(a,.0,.45)); c=t.mix(c,tip,t.ramp(a,.5,1.05)); v=t.math('ADD',t.math('MULTIPLY',r,var),t.math('MULTIPLY',oi.outputs['Random'],var)); h=t.add('ShaderNodeHueSaturation',Color=c); t.set(h,'Value',t.math('ADD',1-var,v)); t.set(h,'Hue',t.math('ADD',.485,t.math('MULTIPLY',oi.outputs['Random'],.03))); c=h.outputs[0]
    d=t.add('ShaderNodeBsdfDiffuse',Color=c); tr=t.add('ShaderNodeBsdfTranslucent',Color=t.mix(c,(1.,.85,.45),.25,'MIX') if False else c); g=t.add('ShaderNodeBsdfGlossy',Roughness=rough); g.inputs['Color'].default_value=(.8,.8,.8,1)
    x=t.N.new('ShaderNodeMixShader'); x.inputs[0].default_value=trans; t.L.new(d.outputs[0],x.inputs[1]); t.L.new(tr.outputs[0],x.inputs[2]); y=t.N.new('ShaderNodeMixShader'); fr=t.add('ShaderNodeFresnel'); fr.inputs[0].default_value=1.35; t.L.new(t.math('MULTIPLY',fr.outputs[0],.6),y.inputs[0]); t.L.new(x.outputs[0],y.inputs[1]); t.L.new(g.outputs[0],y.inputs[2]); t.N.remove(bs); t.L.new(y.outputs[0],out.inputs[0]); return m
def scatter(ground,collection,density,scale=(.7,1.3),wind=.12,windspeed=1.,seed=0,cam=None,far=60,near_dens=None,mask=None,tilt=.15,align=False,viscull=True):
    """GN scatter of collection children on ground w/ wind sway animated by scene time (motion blurred)"""
    g=bpy.data.node_groups.new('scatter','GeometryNodeTree'); g.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry'); t=NT(g); N=g.nodes; L=g.links
    gi=N.new('NodeGroupInput'); go=N.new('NodeGroupOutput'); dp=N.new('GeometryNodeDistributePointsOnFaces'); dp.distribute_method='RANDOM'; L.new(gi.outputs[0],dp.inputs['Mesh']); dp.inputs['Seed'].default_value=seed
    dn=density
    if mask: a=N.new('GeometryNodeInputNamedAttribute'); a.data_type='FLOAT'; a.inputs[0].default_value=mask; dn=t.math('MULTIPLY',a.outputs[0],density)
    t.set(dp,'Density',dn)
    ci=N.new('GeometryNodeCollectionInfo'); ci.inputs[0].default_value=collection; ci.inputs['Separate Children'].default_value=True; ci.inputs['Reset Children'].default_value=True
    ip=N.new('GeometryNodeInstanceOnPoints'); L.new(dp.outputs['Points'],ip.inputs['Points']); L.new(ci.outputs[0],ip.inputs['Instance']); ip.inputs['Pick Instance'].default_value=True
    def rnd(a,b,sd,vec=False):
        r=N.new('FunctionNodeRandomValue'); r.data_type='FLOAT_VECTOR' if vec else 'FLOAT'; i0=[i for i in r.inputs if i.enabled]; i0[0].default_value=a; i0[1].default_value=b; r.inputs['Seed'].default_value=sd; return [o for o in r.outputs if o.enabled][0]
    ri=N.new('FunctionNodeRandomValue'); ri.data_type='INT'; e=[i for i in ri.inputs if i.enabled]; e[0].default_value=0; e[1].default_value=999; L.new([o for o in ri.outputs if o.enabled][0],ip.inputs['Instance Index'])
    st=N.new('GeometryNodeInputSceneTime'); ps=N.new('GeometryNodeInputPosition'); tm=t.math('MULTIPLY',t.math('FLOOR',t.math('ADD',st.outputs['Frame'],.5)),windspeed/24.)
    mv=t.vmath('ADD',t.vmath('SCALE',ps.outputs[0],scale=.35),t.comb(t.math('MULTIPLY',tm,-1.1),t.math('MULTIPLY',tm,-.5),0.)); w1=t.math('SUBTRACT',t.noise(1.,2,mv),.35); w2=t.math('SUBTRACT',t.noise(3.,1,t.vmath('ADD',ps.outputs[0],t.comb(0.,0.,t.math('MULTIPLY',tm,1.8)))),.5)
    sw=t.math('ADD',t.math('MULTIPLY',w1,wind*2.2),t.math('MULTIPLY',w2,wind*.9))
    rz=rnd(0.,6.283,seed+3); tx=rnd(-tilt,tilt,seed+4); 
    r1_=N.new('FunctionNodeEulerToRotation') if hasattr(bpy.types,'FunctionNodeEulerToRotation') else None
    L.new(t.comb(0.,0.,rz),r1_.inputs[0]); r2=N.new('FunctionNodeEulerToRotation'); L.new(t.comb(t.math('ADD',t.math('MULTIPLY',sw,.4),tx),sw,0.),r2.inputs[0]); rr=N.new('FunctionNodeRotateRotation'); L.new(r1_.outputs[0],rr.inputs[0]); L.new(r2.outputs[0],rr.inputs[1]); L.new(rr.outputs[0],ip.inputs['Rotation'])
    L.new(rnd(*scale,seed+5),ip.inputs['Scale']); jg=N.new('GeometryNodeJoinGeometry'); L.new(ip.outputs[0],go.inputs[0])
    o=bpy.data.objects.new('scatter',ground.data.copy()); link(o); o.location=ground.location; m=o.modifiers.new('s','NODES'); m.node_group=g; return o
def fbm(x,y,seed=0,oct=5,f=1.,gain=.5):
    rng=np.random.default_rng(seed); x=np.asarray(x,float); y=np.asarray(y,float); out=np.zeros(x.shape); a=1.
    for o in range(oct):
        for k in range(3):
            th=rng.random()*6.283; p=rng.random()*6.283; ff=f*rng.uniform(.8,1.25); out=out+a*np.sin((x*math.cos(th)+y*math.sin(th))*ff+p+1.3*np.sin((x*math.sin(th)-y*math.cos(th))*ff*.7+p*2))/3
        a*=gain; f*=2.03
    return out
def ground(x0,x1,y0,y1,n,hf,m,masks=None,name='ground'):
    nx=n; ny=max(int(n*(y1-y0)/(x1-x0)),2); X,Y=np.meshgrid(np.linspace(x0,x1,nx),np.linspace(y0,y1,ny)); Z=hf(X,Y); V=np.stack([X,Y,Z],-1).reshape(-1,3); i=np.arange(nx*ny).reshape(ny,nx); F=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4); me=mesh(name,V,F,m); o=link(bpy.data.objects.new(name,me))
    for k,fn in (masks or {}).items(): attr(me,k,'FLOAT','POINT',fn(X,Y).ravel())
    return o
def dirt_mat(a=(.10,.068,.042),b=(.20,.145,.095),scale=3,rough=.95,wet=0):
    m,t,bs,out=mat('dirt'); g=t.N.new('ShaderNodeNewGeometry'); n=t.noise(scale,10,g.outputs['Position'],rough=.62); n2=t.noise(scale*14,6,g.outputs['Position'],rough=.7); t.set(bs,'Base Color',t.mix(t.mix(a,b,t.ramp(n,.3,.7)),(.05,.035,.022),t.ramp(n2,.55,.75))); bs.inputs['Roughness'].default_value=rough; bp=t.add('ShaderNodeBump',Strength=.8,Distance=.03,Height=t.math('ADD',n,t.math('MULTIPLY',n2,.5))); t.L.new(bp.outputs[0],bs.inputs['Normal']); return m
def snow_mat():
    m,t,bs,out=mat('snow'); g=t.N.new('ShaderNodeNewGeometry'); n=t.noise(1.2,8,g.outputs['Position'],rough=.55); n2=t.noise(90,3,g.outputs['Position'],rough=.7); bs.inputs['Base Color'].default_value=(.86,.90,.95,1); bs.inputs['Roughness'].default_value=.55; bs.inputs['Subsurface Weight'].default_value=.0; bs.inputs['Specular IOR Level'].default_value=.35; bp=t.add('ShaderNodeBump',Strength=.45,Distance=.05,Height=t.math('ADD',n,t.math('MULTIPLY',n2,.10))); t.L.new(bp.outputs[0],bs.inputs['Normal']); return m
def needle_mat(c1=(.018,.040,.016),c2=(.050,.085,.030),snow=0.):
    m,t,bs,out=mat('needle'); r=t.add('ShaderNodeAttribute',{'attribute_name':'rnd'}).outputs['Fac']; oi=t.N.new('ShaderNodeObjectInfo'); c=t.mix(c1,c2,r); h=t.add('ShaderNodeHueSaturation',Color=c); t.set(h,'Value',t.math('ADD',.7,t.math('MULTIPLY',oi.outputs['Random'],.6))); c=h.outputs[0]
    if snow: s_=t.add('ShaderNodeAttribute',{'attribute_name':'snow'}).outputs['Fac']; c=t.mix(c,(.86,.90,.95),t.math('MULTIPLY',s_,snow))
    t.set(bs,'Base Color',c); bs.inputs['Roughness'].default_value=.5; tr=t.add('ShaderNodeBsdfTranslucent',Color=c); x=t.N.new('ShaderNodeMixShader'); x.inputs[0].default_value=.3; t.L.new(bs.outputs[0],x.inputs[1]); t.L.new(tr.outputs[0],x.inputs[2]); t.L.new(x.outputs[0],out.inputs[0]); return m
def bark_mat(kind='pine',tint=(1,1,1),rep=(3,10)):
    m,t,bs,out=mat('bark'); B=S+'/dl/npm/_dgreenheck_ez-tree/package/src/lib/assets/bark/'+kind; uv=t.add('ShaderNodeAttribute',{'attribute_name':'buv'}); sc_=t.vmath('MULTIPLY',uv.outputs['Vector'],(rep[0],rep[1],1.))
    def im(s,nc): n=t.N.new('ShaderNodeTexImage'); n.image=bpy.data.images.load(f'{B}_{s}_1k.jpg',check_existing=True); n.image.colorspace_settings.name='Non-Color' if nc else 'sRGB'; t.L.new(sc_,n.inputs[0]); return n
    c=im('color',0); t.set(bs,'Base Color',t.mix(c.outputs[0],tint,1.,'MULTIPLY')); bp=t.add('ShaderNodeBump',Strength=1.,Distance=.03,Height=im('ao',1).outputs[0]); t.L.new(bp.outputs[0],bs.inputs['Normal']); bs.inputs['Roughness'].default_value=.9; return m
def tube(P,R,sides,V,F,UV,vscale=1.):
    P=np.asarray(P); n=len(P); base=len(V); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); up=np.array([1,0,0.]) if abs(T[0][0])<.8 else np.array([0,1.,0]); l=0
    for i in range(n):
        u=np.cross(T[i],up); u/=np.linalg.norm(u); w=np.cross(T[i],u); l+=np.linalg.norm(P[i]-P[i-1]) if i else 0
        for k in range(sides): a=2*math.pi*k/sides; V.append(P[i]+R[i]*(math.cos(a)*u+math.sin(a)*w)); UV.append((k/sides if k<=sides/2 else 1-k/sides,l*vscale,0))
    for i in range(n-1):
        for k in range(sides): a=base+i*sides+k; b=base+i*sides+(k+1)%sides; F.append((a,b,b+sides,a+sides))
def conifer(name,h=16,seed=0,snow=0.,nm=None,bm=None,crown=.06,width=.19,dead=0.,dens=1.,nw=.012,nl=.075,br=1.,irr=0.,sag=.10):
    """spruce/lodgepole; needles modelled as geometry. returns collection"""
    rng=np.random.default_rng(seed); c=coll(name); V,F,UV=[],[],[]; n=14; z=np.linspace(-.3,h,n); wob=np.cumsum(rng.normal(0,.012*h/16,(n,2)),0); r0=h*.0125
    tube(np.c_[wob,z],np.maximum(r0*(1-z/h*.97),.006),12,V,F,UV,.25); NV=[];NF=[];NR=[];NS=[]
    def needles(P,Dr,count,ln,tw):
        P=np.asarray(P); m_=count; t=rng.random(m_)*(len(P)-1); i=t.astype(int); f=(t-i)[:,None]; q=P[i]*(1-f)+P[np.minimum(i+1,len(P)-1)]*f; d=P[np.minimum(i+1,len(P)-1)]-P[i]; d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9; r=rng.normal(0,1,(m_,3)); r-= (r*d).sum(1,keepdims=True)*d; r/=np.linalg.norm(r,axis=1,keepdims=True); r[:,2]=np.maximum(r[:,2],-.35); dd=d*.75+r*.75; dd/=np.linalg.norm(dd,axis=1,keepdims=True); s_=np.cross(dd,rng.normal(0,1,(m_,3))); s_/=np.linalg.norm(s_,axis=1,keepdims=True); L=ln*rng.uniform(.7,1.2,(m_,1)); b=len(NV) if False else sum(len(a) for a in NV); A=np.stack([q-s_*tw/2,q+s_*tw/2,q+dd*L],1).reshape(-1,3); NV.append(A); NF.append(np.arange(m_*3).reshape(-1,3)+b); NR.append(np.repeat(rng.random(m_),3)); sn=np.clip(r[:,2]*1.2+.35+rng.normal(0,.25,m_),0,1); NS.append(np.repeat(sn,3))
    z0=crown*h; z_=z0
    while z_<h*.985:
        k=int(rng.integers(3,6)); fr=(z_-z0)/(h-z0); gap=1-irr*max(0,math.sin(z_*2.1+seed)*math.sin(z_*.83+2*seed)); Lb=h*width*(1-fr)**.75*(.35+.65*min(1,fr*7))+(.12 if br==1 else .03+.09*min(1,(1-fr)*6))
        for j in range(k):
            if rng.random()<dead: continue
            a=rng.random()*6.283; L_=Lb*rng.uniform(.65-.3*irr,1.12+.2*irr)*gap*(1+irr*.35*math.sin(2*a+seed+z_*.6)); up=(.45*fr-.32)+rng.normal(0,.07); m_=6; t=np.linspace(0,1,m_); c0=np.array([np.interp(z_,z,wob[:,0]),np.interp(z_,z,wob[:,1])]); hz=t*L_*math.cos(up); zz=z_+t*L_*math.sin(up)-sag*L_*np.sin(t*math.pi*.9)*(1-fr)+.10*L_*t**3; P=np.c_[c0[0]+hz*math.cos(a),c0[1]+hz*math.sin(a),zz]; tube(P,np.linspace(.012+.012*L_/3,.003,m_),4,V,F,UV,1.)
            ns=int((6+L_*11)*(1+.35*(br-1)))
            for q in range(ns):
                s_=rng.uniform(.12,1); b=np.array([np.interp(s_,t,P[:,k_]) for k_ in range(3)]); sl=(.16+.30*L_*(1-s_)*.8)*rng.uniform(.7,1.2); sa=a+rng.choice([-1,1])*rng.uniform(.6,1.1); e=b+np.array([math.cos(sa)*sl,math.sin(sa)*sl,-.10*sl+rng.normal(0,.05)*sl]); mid=(b+e)/2+np.array([0,0,.04*sl]); needles([b,mid,e],None,int((30+190*sl)*dens),nl,nw)
            needles(P[2:],None,int(110*L_*dens),nl,nw)
        z_+=h*.016*rng.uniform(.6,1.4)*(1.25-.6*fr)/br+.03/br
    if br!=1: tp_=np.array([[wob[-1,0],wob[-1,1],h*.955],[wob[-1,0],wob[-1,1],h*.98],[wob[-1,0]+.01,wob[-1,1],h+.10]]); tube(tp_,[.014,.010,.003],5,V,F,UV); needles(tp_,None,int(420*dens),nl*.9,nw)
    tm=mesh(name+'t',np.array(V),np.array(F),bm); attr(tm,'buv','FLOAT_VECTOR','POINT',np.array(UV)); link(bpy.data.objects.new(name+'t',tm),c)
    A=np.concatenate(NV); me=mesh(name+'n',A,np.concatenate(NF),nm,smooth=False); 
    if len(me.vertices)==len(A): attr(me,'rnd','FLOAT','POINT',np.concatenate(NR)); attr(me,'snow','FLOAT','POINT',np.concatenate(NS))
    link(bpy.data.objects.new(name+'n',me),c); return c
def plate_card(img,dist,fov,az=0.,strength=1.,center=(0,0,0),pitch=0.,flip=False,aspect=None,zoff=0.):
    """emissive curved card showing EXR plate rendered with perspective fov, seen from center"""
    im=bpy.data.images.load(img); W,H=im.size; hw=dist*math.tan(math.radians(fov/2)); hh=hw*H/W; p=math.radians(pitch); V=[]
    K_=1.7
    for sx,sz in((-K_,-1),(K_,-1),(K_,1),(-K_,1)):
        x=sx*hw; y=dist*math.cos(p)-sz*hh*math.sin(p); z=dist*math.sin(p)+sz*hh*math.cos(p); a=math.radians(az); V.append((center[0]+x*math.cos(a)+y*math.sin(a),center[1]-x*math.sin(a)+y*math.cos(a),center[2]+z+zoff))
    m,t,bs,out=mat('plate'); t.N.remove(bs); i=t.N.new('ShaderNodeTexImage'); i.image=im; i.extension='MIRROR'; i.interpolation='Cubic'; uv=t.add('ShaderNodeAttribute',{'attribute_name':'uv'}); t.L.new(uv.outputs['Vector'],i.inputs[0]); e=t.N.new('ShaderNodeEmission'); t.L.new(i.outputs[0],e.inputs[0]); e.inputs[1].default_value=strength; t.L.new(e.outputs[0],out.inputs[0])
    me=mesh('plate',V,[(0,1,2,3)],m,smooth=False); e_=(K_-1)/2; u=np.array([(-e_,0,0),(1+e_,0,0),(1+e_,1,0),(-e_,1,0)],'f4'); u[:,0]=1-u[:,0] if flip else u[:,0]; attr(me,'uv','FLOAT_VECTOR','POINT',u); o=link(bpy.data.objects.new('plate',me)); o.visible_shadow=False; o.visible_diffuse=False; m.cycles.emission_sampling='NONE'; return o
def depth_pass():
    vl=SC.view_layers[0]; vl.use_pass_mist=True
def render(path): SC.render.filepath=path; bpy.ops.render.render(write_still=True)

class Bits:
    """ballistic debris (droplets / snow / dirt) as tiny tetra blobs with shutter motion"""
    def __init__(s,emit,m,size,seed=0,g=9.8,drag=0.6,name='bits',rnd=False):
        """emit: dict t0(frame), p(n,3), v(n,3) , life(frames); slow = time scale (s per frame)"""
        s.e=emit; n=len(emit['t0']); rng=np.random.default_rng(seed); T=np.array([(1,1,1),(-1,-1,1),(-1,1,-1),(1,-1,-1),(0,0,1.6),(0,0,-1.6)],float)*.6; T=np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)],float); F=np.array([(0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5)])
        if rnd:
            Tl=[tuple(x) for x in T]; F2=[]
            def md(a,b):
                q=np.array(Tl[a])+np.array(Tl[b]); q=tuple(np.round(q/np.linalg.norm(q),6))
                if q not in Tl: Tl.append(q)
                return Tl.index(q)
            for a,b,c in F: x,y,z=md(a,b),md(b,c),md(c,a); F2+=[(a,x,z),(x,b,y),(z,y,c),(x,y,z)]
            T=np.array(Tl); F=np.array(F2)
        nv=len(T)
        s.sz=size*rng.lognormal(0,.55,n); s.T=T; s.jit=rng.uniform(.6,1.4,(n,nv,1)) if not rnd else rng.uniform(.93,1.07,(n,nv,1)); s.g=g; s.drag=drag; s.n=n
        s.me=mesh(name,np.zeros((n*nv,3))+np.tile(T,(n,1))*.001,(F[None]+np.arange(n)[:,None,None]*nv).reshape(-1,3),m); s.o=link(bpy.data.objects.new(name,s.me)); shutter(s.o)
    def pos(s,t):
        e=s.e; a=(t-e['t0']); al=(a>0)&(a<e['life']); tt=np.clip(a,0,None)*e['dt']; k=s.drag; d=(1-np.exp(-k*tt))/k; P=e['p']+e['v']*d[:,None]; P[:,2]-=s.g*(tt-d)/k; return P,al&(P[:,2]>e.get('floor',-9))
    def pose(s,f):
        A,la=s.pos(f-.25); B,lb=s.pos(f+.25); ok=(la&lb)[:,None,None]
        for nm,P in(('pA',A),('pB',B)): V=P[:,None]+s.T[None]*s.jit*s.sz[:,None,None]*ok; V=np.where(ok,V,np.array([0,0,-50.])); attr(s.me,nm,'FLOAT_VECTOR','POINT',V.reshape(-1,3))
        s.me.update_tag()
def rigid_part(a,V,F,m,anchor,tip=None):
    """attach mesh given in rest metres to cage vertices `anchor` rigidly"""
    me=mesh('part',V,F,m); o=link(bpy.data.objects.new('part',me),a.coll); shutter(o); src=a.rest[anchor]*a.sc; V=np.asarray(V)
    if tip is not None: attr(me,'tipw','FLOAT','POINT',tip)
    def fn(s,PA,PB):
        for nm,P in(('pA',PA),('pB',PB)): R,t=rigid(src,P[anchor]*s.sc); attr(me,nm,'FLOAT_VECTOR','POINT',V@R.T+t)
        me.update_tag()
    a.extra.append(fn); fn(a,a.rest,a.rest); return o
class LongHair:
    """mane / tail: strands gathered into locks, trailing in the airflow with a travelling wave"""
    def __init__(s,a,idx,n,length,col,back=(0,1.,.15),drop=.7,wave=.22,seed=0,rad=.0009,seg=14,spread=.02,locks=60,fall=0.,taper=(1.,1.),hug=0.):
        rng=np.random.default_rng(seed); s.a=a; s.idx=np.array(idx); s.seg=seg; m=len(idx)-1; g=rng.integers(0,locks,n); s.g=g
        uL=np.sort(rng.random(locks))*m; s.lk=np.minimum(uL.astype(int),m-1); s.lu=(uL-s.lk)[:,None]; uu=np.clip(uL[g]+rng.normal(0,.5*m/locks+.02,n),0,m-1e-4); s.k=uu.astype(int); s.u=(uu-s.k)[:,None]; s.off=rng.normal(0,spread,(n,3))*[1,.7,.4]
        tp=np.interp(uL/m,[0,.12,.8,1],[taper[0],1,1,taper[1]]); s.L=length*rng.uniform(.65,1.15,locks)*tp; s.len=s.L[g]*rng.uniform(.55,1.08,n); s.back=np.array(back)+rng.normal(0,1,(locks,3))*[.10,.06,.13]; s.fall=fall*rng.uniform(.5,1.4,locks); s.drop=drop*rng.uniform(.6,1.4,locks); s.wave=wave*rng.uniform(.6,1.5,locks); s.ph=uL/m*2.6+rng.normal(0,.7,locks); s.hug=hug
        q=np.linspace(0,1,seg); s.q=q; s.cv=rng.uniform(.45,.92,n)[:,None]; fz=np.cumsum(rng.normal(0,1,(n,seg,3)),1)*np.sqrt(1/seg); s.fz=fz*(length*.045)*q[None,:,None]; s.stray=(rng.random(n)<.10)
        cu=bpy.data.hair_curves.new('mane'); cu.add_curves([seg]*n); cu.points.foreach_set('radius',(np.outer(rng.uniform(.7,1.2,n),np.interp(q,[0,.5,1],[1,.85,.12]))*rad).astype('f4').ravel()); c=np.array(col)*rng.lognormal(0,.22,(n,1))*rng.lognormal(0,.18,locks)[g][:,None]; attr(cu,'col','FLOAT_COLOR','CURVE',np.c_[c,np.ones(n)]); cu.materials.append(hair_mat(.5,.32)); s.cu=cu; o=link(bpy.data.objects.new('mane',cu),a.coll); shutter(o); a.extra.append(s.pose)
    def at(s,P,t):
        X=P*s.a.sc; b=np.arange(0,4); Rw,_=rigid(s.a.rest[:494][::7],P[:494][::7]); yw=Rw@np.array([0,1.,0]); yw[2]*=.5; yw/=np.linalg.norm(yw); xw=np.cross(yw,[0,0,1.]); xw/=np.linalg.norm(xw); R=X[s.idx]; rl=R[s.lk]*(1-s.lu)+R[s.lk+1]*s.lu; r=R[s.k]*(1-s.u)+R[s.k+1]*s.u+s.off; q=s.q[None]; w=t*.50+s.ph[:,None]-q*3.6; w2=t*.83+s.ph[:,None]*1.7-q*5.; W=s.wave[:,None]
        # unit-length lock shape, integrated from its direction so strands never stretch
        dx=s.back[:,0:1]+s.fall[:,None]*(1-.35*q)+W*.8*np.sin(w*.8+1.3)*q**.7; dy=s.back[:,1:2]*np.ones_like(q)+W*.2*np.sin(w2)*q; dz=s.back[:,2:3]-s.drop[:,None]*q**.8*1.5+W*1.25*np.sin(w)*q**.7+W*.35*np.sin(w2)*q
        d=dx[...,None]*xw+dy[...,None]*yw+dz[...,None]*np.array([0,0,1.]); d/=np.linalg.norm(d,axis=-1,keepdims=True); shp=np.concatenate([np.zeros((len(d),1,3)),np.cumsum(d[:,:-1],1)],1)/(s.seg-1)
        own=r[:,None]+shp[s.g]*s.len[:,None,None]+s.fz*(1+1.2*s.stray)[:,None,None]; tip=rl[s.g][:,None]+shp[s.g]*s.len[:,None,None]+s.fz*.35; c=(s.cv*np.where(s.stray,.25,1)[:,None]*s.q[None]**.8)[...,None]; return own*(1-c)+tip*c
    def pose(s,a,PA,PB):
        t=a.time; attr(s.cu,'pA','FLOAT_VECTOR','POINT',s.at(PA,t-.25)); B=s.at(PB,t+.25).astype('f4'); attr(s.cu,'pB','FLOAT_VECTOR','POINT',B); s.cu.position_data.foreach_set('vector',B.ravel()); s.cu.update_tag()
class Bird:
    def __init__(s,name,span,coll_=None):
        d=load(name); s.A=d['verts']; T=d['loops'].reshape(-1,3); n=s.A.shape[1]; s.M,s.Q,par=subdiv(T.tolist(),n,2); s.sc=span/max(np.ptp(X[:,0]) for X in s.A); m,t,bs,out=mat('bird'); a=t.add('ShaderNodeAttribute',{'attribute_name':'col'}).outputs[0]; r=t.add('ShaderNodeAttribute',{'attribute_name':'rest'}).outputs['Vector']
        st=t.vmath('MULTIPLY',r,(9.,1.6,3.)); w=t.N.new('ShaderNodeTexWave'); w.wave_type='BANDS'; w.bands_direction='X'; w.inputs['Scale'].default_value=2.6; w.inputs['Distortion'].default_value=2.5; w.inputs['Detail'].default_value=3; t.L.new(t.vmath('MULTIPLY',r,(4.2,1.1,1.)),w.inputs[0]); n_=t.noise(4,7,st); c=t.mix(t.vmath('SCALE',a,scale=.45),a,t.math('ADD',t.math('MULTIPLY',w.outputs[1],.28),t.math('MULTIPLY',n_,.75))); t.set(bs,'Base Color',c); bs.inputs['Roughness'].default_value=.6; bp=t.add('ShaderNodeBump',Strength=.4,Distance=.006,Height=t.math('ADD',t.math('MULTIPLY',w.outputs[1],.4),n_)); t.L.new(bp.outputs[0],bs.inputs['Normal'])
        V=s.M@s.A[0]*s.sc; me=mesh(name,V,s.Q,m); s.me=me; s.o=link(bpy.data.objects.new(name,me),coll_); fc=d['col']; vc=np.zeros((n,3)); cn=np.zeros(n)
        for k in range(3): np.add.at(vc,T[:,k],fc); np.add.at(cn,T[:,k],1)
        vc/=cn[:,None]; br=(vc[:,0]<.3); vc=np.where(br[:,None],vc*[.42,.36,.30],vc**1.4*.9); attr(me,'col','FLOAT_COLOR','POINT',np.c_[s.M@vc,np.ones(len(V))]); flat=s.A[np.argmax([np.ptp(X[:,0]) for X in s.A])]; attr(me,'rest','FLOAT_VECTOR','POINT',s.M@flat*s.sc); shutter(s.o)
    def pose(s,PA,PB):
        for nm,P in(('pA',PA),('pB',PB)): attr(s.me,nm,'FLOAT_VECTOR','POINT',s.M@P)
        s.me.update_tag()

def lerp1(a,b,t): return a*(1-t)+b*t
def dress(a,name,variant=None):
    if name=='bison':
        V,F,UV=[],[],[]; t=np.linspace(0,1,17); hm,tt,bs,out=mat('horn'); bs.inputs['Base Color'].default_value=(.030,.026,.022,1); bs.inputs['Roughness'].default_value=.52
        for sg in(1,-1):
            P=np.stack([sg*(.150+.335*np.sin(t*1.75)-.100*t**2.5),-.915+.05*t,1.255-.045*np.sin(t*3.1)*(1-t)+.40*t**1.9],1); tube(P,.072*(1-t)**.72*(1+.035*np.sin(t*46)*(t<.55))+.002,14,V,F,UV)
        anc=np.where((a.rest[:,1]<-60)&(a.rest[:,2]>85))[0]; rigid_part(a,np.array(V),np.array(F),hm,anc)
    if name=='horse':
        P={'bay':(.010,.007,.006),'black':(.009,.007,.007),'buckskin':(.014,.010,.008),'chestnut':(.22,.09,.035),'grey':(.30,.29,.28),'palomino':(.68,.58,.44)}[variant or 'bay']
        b_={'bay':.0,'black':.25,'buckskin':.12,'grey':.05}.get(variant or 'bay',.1)
        a.mane=LongHair(a,[42,10,44,17],9000,.44,P,back=(0,.92,.30),drop=.85,wave=.30,rad=.0008,spread=.012,locks=74,fall=-.50,taper=(.45,.7)); a.fore=LongHair(a,[17,18],900,.24,P,back=(0,.75,.35),drop=.8,wave=.25,seed=5,rad=.0008,spread=.012,locks=9,fall=-.2)
        a.tail=LongHair(a,[33,34,458],8000,.80,P,back=(0,1.05,.16),drop=.62,wave=.30,seed=3,rad=.0009,spread=.022,locks=44,fall=0.)
def bench(): pass
