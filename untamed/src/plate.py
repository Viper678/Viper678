# Render Teton background plates. usage: plate.py S out sunaz sunel mode w h lens camE camN camH az
import bpy,numpy as np,sys,math
S,out,sunaz,sunel,mode,W,H,fov,cE,cN,cH,az,pitch=sys.argv[1:14]; sunaz,sunel,fov,cE,cN,cH,az,pitch=map(float,(sunaz,sunel,fov,cE,cN,cH,az,pitch)); spp=int(sys.argv[14])
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
Z=np.load(S+'/dl/dem/dem.npy'); n=Z.shape[0]; E0,N1=504000.,4858000.
# crop to wedge
E=E0+10*(np.arange(n)+.5); N=N1-10*(np.arange(n)+.5)
a=math.radians(az); 
EE,NN=np.meshgrid(E-cE,N-cN); f=EE*math.sin(a)+NN*math.cos(a); r=EE*math.cos(a)-NN*math.sin(a)
inside=(f>300)&(np.abs(r)<(f+600)*math.tan(math.radians(fov/2+3)))
# small-scale ridge detail on steep terrain
rng=np.random.default_rng(3)
from scipy.ndimage import gaussian_filter,zoom
gy,gx=np.gradient(Z,10); slope=np.hypot(gx,gy)
det=sum(gaussian_filter(rng.standard_normal(Z.shape).astype('f4'),s)*s*2.2 for s in (1,2,4)); det=-np.abs(det)
Z=Z+det*np.clip((slope-.45)*1.4,0,1)*2.2
R=6371000*1.15; Z=Z-((EE**2+NN**2)/(2*R))
idx=-np.ones(n*n,int); quad=inside[:-1,:-1]&inside[1:,1:]
qi=np.argwhere(quad); v=np.stack([qi[:,0]*n+qi[:,1],(qi[:,0]+1)*n+qi[:,1],(qi[:,0]+1)*n+qi[:,1]+1,qi[:,0]*n+qi[:,1]+1],1)
u,inv=np.unique(v,return_inverse=True); print('verts',len(u),'quads',len(v))
P=np.stack([(EE.ravel()[u]),(NN.ravel()[u]),Z.ravel()[u]-cH],1)/100. # 1 unit = 100 m
me=bpy.data.meshes.new('t'); me.vertices.add(len(u)); me.vertices.foreach_set('co',P.astype('f').ravel())
me.loops.add(len(v)*4); me.loops.foreach_set('vertex_index',inv.reshape(-1).astype('i')); me.polygons.add(len(v)); me.polygons.foreach_set('loop_start',np.arange(0,len(v)*4,4,dtype='i'))
uv=me.uv_layers.new(name='uv'); U=np.stack([(EE.ravel()[u]+cE-E0)/30000,1-(N1-(NN.ravel()[u]+cN))/30000],1); uv.data.foreach_set('uv',U[inv.reshape(-1)].astype('f').ravel())
me.update(calc_edges=True); me.shade_smooth(); o=bpy.data.objects.new('t',me); sc.collection.objects.link(o)
def nodes(m): m.use_nodes=True; nt=m.node_tree; return nt,nt.nodes,nt.links
m=bpy.data.materials.new('t'); me.materials.append(m); nt,N_,L_=nodes(m); bs=N_['Principled BSDF']
def add(t,**k):
    x=N_.new(t); [setattr(x,a,b) for a,b in k.items()]; return x
def mix(a,b,fac,mode='MIX'):
    x=N_.new('ShaderNodeMix'); x.data_type='RGBA'; x.blend_type=mode
    for s,val in ((0,fac),(6,a),(7,b)):
        if hasattr(val,'node'): L_.new(val,x.inputs[s])
        else: x.inputs[s].default_value=val if s==0 else (*val,1)
    return x.outputs[2]
def math_(op,a,b=0,clamp=False):
    x=N_.new('ShaderNodeMath'); x.operation=op; x.use_clamp=clamp
    for s,val in ((0,a),(1,b)):
        if hasattr(val,'node'): L_.new(val,x.inputs[s])
        else: x.inputs[s].default_value=val
    return x.outputs[0]
def ramp(v,a,b): return math_('DIVIDE',math_('SUBTRACT',v,a),b-a,True)
geo=add('ShaderNodeNewGeometry'); sep=add('ShaderNodeSeparateXYZ'); L_.new(geo.outputs['Normal'],sep.inputs[0]); up=sep.outputs[2]
sp=add('ShaderNodeSeparateXYZ'); L_.new(geo.outputs['Position'],sp.inputs[0]); alt=sp.outputs[2]
ns=add('ShaderNodeTexNoise'); ns.inputs['Scale'].default_value=3.; ns.inputs['Detail'].default_value=9; L_.new(geo.outputs['Position'],ns.inputs['Vector'])
nf=add('ShaderNodeTexNoise'); nf.inputs['Scale'].default_value=.35; nf.inputs['Detail'].default_value=8; L_.new(geo.outputs['Position'],nf.inputs['Vector'])
img=add('ShaderNodeTexImage'); img.image=bpy.data.images.load(S+'/dl/dem/tci.png'); img.interpolation='Cubic'
g=add('ShaderNodeGamma'); L_.new(img.outputs[0],g.inputs[0]); g.inputs[1].default_value=1.0
hsv=add('ShaderNodeHueSaturation'); hsv.inputs['Saturation'].default_value=.55; hsv.inputs['Value'].default_value=.6; L_.new(g.outputs[0],hsv.inputs['Color'])
rock=mix((.035,.033,.035),(.17,.155,.145),ns.outputs[0]); 
base=mix(hsv.outputs[0],rock,ramp(alt,(2300-cH)/100,(2800-cH)/100)); base=mix(hsv.outputs[0],base,.65)
# forest darkening below timberline on gentle slopes comes from satellite already
snowalt=dict(dawn=(2550,3250),snow=(1700,2100),gold=(2700,3450))[mode]
sn=math_('MULTIPLY',ramp(math_('ADD',alt,math_('MULTIPLY',math_('SUBTRACT',nf.outputs[0],.5),9)),(snowalt[0]-cH)/100,(snowalt[1]-cH)/100),ramp(math_('ADD',up,math_('MULTIPLY',math_('SUBTRACT',ns.outputs[0],.5),.55)),.66,.78),True)
col=mix(base,(.80,.84,.90),sn)
L_.new(col,bs.inputs['Base Color']); bs.inputs['Roughness'].default_value=.85; bs.inputs['Specular IOR Level'].default_value=.15
bp=add('ShaderNodeBump'); bp.inputs['Strength'].default_value=.7; bp.inputs['Distance'].default_value=.12; L_.new(ns.outputs[0],bp.inputs['Height']); L_.new(bp.outputs[0],bs.inputs['Normal'])
# ---- forest
from PIL import Image
im=np.array(Image.open(S+'/dl/dem/tci.png')).astype('f4'); lum=im.mean(-1); grn=im[...,1]-im[...,0]*.92
ew=gaussian_filter(((lum<62)&(grn>-1)&(im[...,2]<60)).astype('f4'),1.0)
Zr=np.load(S+'/dl/dem/dem.npy'); ok=inside&(Zr<2950+80*np.sin(EE/170)*np.cos(NN/230))&(Zr>2075)&(slope<1.35); pr=np.clip(ew*1.5,0,1)*ok*np.clip((2980-Zr)/250,0,1)*np.clip(1.7-f/14000,.25,1)
if mode=='snow': pr*=.8
rngf=np.random.default_rng(1); M=int(1300000); cp=np.cumsum(pr.ravel()); k=np.searchsorted(cp,rngf.random(M)*cp[-1]); k=np.unique(np.r_[k]) if False else k
i_,j_=k//n,k%n; ox,oy=rngf.random((2,M))-.5; ex=EE[i_,j_]+ox*10; ny=NN[i_,j_]-oy*10; zz=Z[i_,j_]+gx[i_,j_]*ox*10+gy[i_,j_]*oy*10-cH-1
tp=bpy.data.meshes.new('pts'); tp.vertices.add(M); tp.vertices.foreach_set('co',(np.stack([ex,ny,zz],1)/100).astype('f').ravel()); to=bpy.data.objects.new('pts',tp); sc.collection.objects.link(to)
a_=tp.attributes.new('s','FLOAT','POINT'); a_.data.foreach_set('value',(rngf.lognormal(-.05,.3,M)*np.clip((3050-Zr[i_,j_])/500,.35,1)).astype('f'))
fm=bpy.data.materials.new('f'); nt,N_,L_=nodes(fm); oi=add('ShaderNodeObjectInfo'); cf=mix((.012,.022,.012),(.035,.05,.022),oi.outputs['Random']); 
if mode=='snow': cf=mix(cf,(.6,.65,.72),.35)
L_.new(cf,N_['Principled BSDF'].inputs['Base Color']); N_['Principled BSDF'].inputs['Roughness'].default_value=.9
tc=bpy.data.collections.new('trees')
for v_ in range(5):
    VV=[];FF=[]; hT=rngf.uniform(13,19)/100; wT=hT*rngf.uniform(.14,.2)
    for l_ in range(6):
        z0=hT*(.08+.15*l_); r_=wT*(1-l_/6.3); b=len(VV); VV.append((0,0,z0+hT*.26)); sd=9
        for q_ in range(sd): th=6.283*q_/sd+l_; rr_=r_*rngf.uniform(.55,1.15); VV.append((rr_*math.cos(th),rr_*math.sin(th),z0-rngf.uniform(0,.03)*hT))
        FF+=[(b,b+1+q_,b+1+(q_+1)%sd) for q_ in range(sd)]
    tm=bpy.data.meshes.new('tr'); tm.from_pydata(VV,[],FF); tm.materials.append(fm); tc.objects.link(bpy.data.objects.new('tr',tm))
g_=bpy.data.node_groups.new('f','GeometryNodeTree'); g_.interface.new_socket('G',in_out='INPUT',socket_type='NodeSocketGeometry'); g_.interface.new_socket('G',in_out='OUTPUT',socket_type='NodeSocketGeometry'); GN=g_.nodes; GL=g_.links
gi=GN.new('NodeGroupInput');go=GN.new('NodeGroupOutput'); ci=GN.new('GeometryNodeCollectionInfo'); ci.inputs[0].default_value=tc; ci.inputs['Separate Children'].default_value=True; ci.inputs['Reset Children'].default_value=True; mp=GN.new('GeometryNodeMeshToPoints'); GL.new(gi.outputs[0],mp.inputs[0]); ip=GN.new('GeometryNodeInstanceOnPoints'); GL.new(mp.outputs[0],ip.inputs[0]); GL.new(ci.outputs[0],ip.inputs['Instance']); ip.inputs['Pick Instance'].default_value=True; na=GN.new('GeometryNodeInputNamedAttribute'); na.data_type='FLOAT'; na.inputs[0].default_value='s'; GL.new(na.outputs[0],ip.inputs['Scale']); GL.new(ip.outputs[0],go.inputs[0])
to.modifiers.new('f','NODES').node_group=g_
# aerial perspective : colour by distance done in post through depth
cam=bpy.data.cameras.new('c'); co=bpy.data.objects.new('c',cam); sc.collection.objects.link(co); sc.camera=co; cam.angle=math.radians(fov); cam.clip_end=1e5
co.rotation_euler=(math.pi/2+math.radians(pitch),0,-a)
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; wn=w.node_tree; sky=wn.nodes.new('ShaderNodeTexSky')
print([i.identifier for i in sky.bl_rna.properties['sky_type'].enum_items])
sky.sky_type='MULTIPLE_SCATTERING' if 'MULTIPLE_SCATTERING' in [i.identifier for i in sky.bl_rna.properties['sky_type'].enum_items] else 'NISHITA'
sky.sun_elevation=math.radians(sunel); sky.sun_rotation=math.radians(sunaz); sky.sun_disc=True; sky.sun_size=math.radians(1.2); sky.altitude=2100
try: sky.aerosol_density=1.6
except Exception: sky.dust_density=1.6
wn.links.new(sky.outputs[0],wn.nodes['Background'].inputs[0]); wn.nodes['Background'].inputs[1].default_value=1
sc.render.engine='CYCLES'; c=sc.cycles; c.samples=spp; c.use_denoising=True; c.max_bounces=2; c.adaptive_threshold=.02; c.denoising_prefilter='ACCURATE'
sc.render.resolution_x=int(W); sc.render.resolution_y=int(H)
vl=sc.view_layers[0]; vl.use_pass_z=True
sc.render.image_settings.file_format='OPEN_EXR_MULTILAYER' if False else 'OPEN_EXR'
sc.view_settings.view_transform='Standard'
# z pass via compositor-less route: second quick render with depth material
sc.render.filepath=out+'.exr'; bpy.ops.render.render(write_still=True)
em=bpy.data.materials.new('z'); nt,N_,L_=nodes(em); cd=add('ShaderNodeCameraData'); e=add('ShaderNodeEmission'); L_.new(cd.outputs['View Distance'],e.inputs[0]); L_.new(e.outputs[0],N_['Material Output'].inputs[0]); me.materials[0]=em; [ob.data.materials.__setitem__(0,em) for ob in tc.objects]
c.samples=4; c.use_denoising=False; wn.nodes['Background'].inputs[1].default_value=0; sc.render.filter_size=1.0
wn.nodes['Background'].inputs[0].default_value=(0,0,0,1); [wn.links.remove(l) for l in list(wn.links) if l.to_node==wn.nodes['Background']]
sc.render.filepath=out+'_z.exr'; bpy.ops.render.render(write_still=True)
