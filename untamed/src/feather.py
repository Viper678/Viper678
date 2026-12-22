"""Bald eagle built feather by feather over a deforming flight cage."""
from wild import *
def tps(X,Q,lam):
    """linear operator mapping values at 2-D sites X to points Q (smoothing thin-plate spline, reproduces affine maps)"""
    phi=lambda r2: .5*r2*np.log(r2+1e-9); d=lambda a,b: ((a[:,None]-b[None])**2).sum(-1); n=len(X); P=np.c_[np.ones(n),X]
    K=np.block([[phi(d(X,X))+lam*np.eye(n),P],[P.T,np.zeros((3,3))]]); return np.c_[phi(d(Q,X)),np.ones(len(Q)),Q]@np.linalg.inv(K)[:,:n]
def feather_mat():
    m,t,bs,out=mat('feather'); a=t.add('ShaderNodeAttribute',{'attribute_name':'col'}).outputs[0]; q=t.sep(t.add('ShaderNodeAttribute',{'attribute_name':'sv'}).outputs['Vector']); s_,v,r=q[0],q[1],q[2]
    av=t.math('ABSOLUTE',v); br=t.math('SUBTRACT',t.math('MULTIPLY',s_,26.),t.math('MULTIPLY',av,3.2)) # barb coordinate
    n1=t.noise(1.,3,t.comb(t.math('MULTIPLY',br,2.2),t.math('MULTIPLY',v,.7),t.math('MULTIPLY',r,37.))); n2=t.noise(1.,4,t.comb(t.math('MULTIPLY',s_,3.),t.math('MULTIPLY',v,1.5),t.math('MULTIPLY',r,91.)))
    c=t.mix(t.vmath('SCALE',a,scale=.62),t.vmath('SCALE',a,scale=1.30),n1); c=t.mix(t.vmath('SCALE',c,scale=.7),c,t.ramp(n2,.3,.6))
    edge=t.math('MULTIPLY',t.math('MAXIMUM',t.ramp(av,.80,1.),t.ramp(s_,.90,1.)),.38); c=t.mix(c,t.vmath('ADD',t.vmath('SCALE',a,scale=1.9),(.022,.014,.008)),edge)
    sh=t.math('SUBTRACT',1.,t.ramp(av,.03,.075)); c=t.mix(c,t.vmath('ADD',t.vmath('SCALE',a,scale=.9),(.035,.026,.018)),t.math('MULTIPLY',sh,.7)); t.set(bs,'Base Color',c); t.set(bs,'Roughness',t.math('ADD',.42,t.math('MULTIPLY',n1,.25))); bs.inputs['Specular IOR Level'].default_value=.4; bs.inputs['Sheen Weight'].default_value=.12; bs.inputs['Sheen Roughness'].default_value=.4
    h=t.math('ADD',t.math('MULTIPLY',t.noise(1.,2,t.comb(t.math('MULTIPLY',br,6.),0.,t.math('MULTIPLY',r,11.))),.0011),t.math('MULTIPLY',sh,.0012)); bp=t.add('ShaderNodeBump',Strength=.7,Distance=1.,Height=h); t.L.new(bp.outputs[0],bs.inputs['Normal'])
    tr=t.N.new('ShaderNodeBsdfTranslucent'); t.set(tr,'Color',t.vmath('SCALE',c,scale=1.6)); mx=t.N.new('ShaderNodeMixShader'); mx.inputs[0].default_value=.16; t.L.new(bs.outputs[0],mx.inputs[1]); t.L.new(tr.outputs[0],mx.inputs[2]); t.L.new(mx.outputs[0],out.inputs[0]); return m
BR=pal(.060,.033,.018); DK=pal(.028,.017,.012); WH=pal(.74,.71,.65)
class Eagle:
    def __init__(s,span=2.15,seed=0):
        d=load('eagle'); s.A=d['verts']; T=d['loops'].reshape(-1,3); sp=[np.ptp(X[:,0]) for X in s.A]; s.flat=int(np.argmax(sp)); s.sc=span/max(sp); X=s.A[s.flat]*s.sc; n=len(X); s.rng=rng=np.random.default_rng(seed); s.parts=[]; fm=feather_mat(); s.fm=fm
        col=d['col']; pale=col.min(1)>.3; yel=(col[:,0]>.4)&(col[:,2]<.3)
        ax=np.abs(X[:,0]); wing=(ax>.13)&(X[:,1]<.17); s.bodyF=~((ax[T].min(1)>.075)&(X[T][:,:,1]<.17).all(1)&(X[T][:,:,1]>-.27).all(1)|(ax[T].max(1)>.24))&~((X[T][:,:,1]>.17).any(1)&(X[T][:,:,2]>-.2).all(1)&~yel)
        # ---- body skin + beak/eye/feet
        s.M,s.Q,par=subdiv(T.tolist(),n,2); V=s.M@X; vc=np.zeros((n,3)); cn=np.zeros(n)
        for k in range(3): np.add.at(vc,T[:,k],col); np.add.at(cn,T[:,k],1)
        vc/=np.maximum(cn,1)[:,None]; keepv=np.zeros(n,bool); keepv[np.unique(T[s.bodyF])]=1; kf=(s.M@keepv.astype(float))[s.Q].min(1)>.985; m,t,bs,o=mat('birdskin'); t.set(bs,'Base Color',t.add('ShaderNodeAttribute',{'attribute_name':'col'}).outputs[0]); bs.inputs['Roughness'].default_value=.38; bs.inputs['Coat Weight'].default_value=.15
        me=mesh('birdbody',V,s.Q[kf],m); attr(me,'col','FLOAT_COLOR','POINT',np.c_[s.M@np.where((vc[:,0]<.3)[:,None],vc*[.5,.42,.36],vc**1.3*.9),np.ones(len(V))]); shutter(link(bpy.data.objects.new('birdbody',me))); s.me=me
        # ---- contour feathers on the body, bound to the subdivided cage
        N=s.nrm(V); Qk=s.Q[kf]; ar=np.linalg.norm(np.cross(V[Qk[:,2]]-V[Qk[:,0]],V[Qk[:,3]]-V[Qk[:,1]]),axis=1); c0=V[Qk].mean(1); yv=np.zeros(n); np.add.at(yv,T.ravel(),np.repeat(yel|(col.max(1)<.05),3)); bare=(s.M@(yv>0).astype(float))[Qk].mean(1)>.35; whitev=(s.M@((vc[:,0]>.45)|(yv>0)&(X[:,1]<-.3)).astype(float))[Qk].mean(1); hd=c0[:,1]<-.27
        ey=np.array([X[np.unique(T[(col.max(1)<.05)])]]).reshape(-1,3); print('eyeverts',len(ey),ey.mean(0) if len(ey) else 0); dn=cKDTree(ey).query(c0)[0] if len(ey) else np.ones(len(c0)); w=ar*(~bare)*np.where(hd,5.,1.)*(dn>.0085); nb=8200; f=rng.choice(len(Qk),nb,p=w/w.sum()); u,v=rng.random((2,nb)); bw=np.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],1); s.bq,s.bw=Qk[f],bw; root=np.einsum('ij,ijk->ik',bw,V[s.bq]); hw=sm(-root[:,1],.275,.325)
        L=lerp(np.full(nb,.060)[...,None],np.array([.024]),hw)[:,0]*rng.lognormal(0,.14,nb)*(1-.35*sm(-root[:,1],.36,.44)); rn=np.einsum('ij,ijk->ik',bw,N[s.bq]); fr=np.clip(1-(rn[:,1]/np.linalg.norm(rn,axis=1))**2,0,1)**.5; L=L*np.where(hw>.5,.55+.45*fr,.42+.58*sm(fr,.45,.95)); W=L*np.where(hw>.5,.17,.27); ns,nv=6,3; q=np.linspace(0,1,ns); vv=np.array([-1,0,1.]); prof=np.interp(q,[0,.25,.6,.85,1],[.35,.9,1,.8,.18]); 
        lift=np.interp(q,[0,1],[0,1])
        s.bl=np.stack([np.broadcast_to((q[None,:,None]*L[:,None,None]),(nb,ns,nv)),vv[None,None]*prof[None,:,None]*W[:,None,None],.0015+(lift[None,:,None]*.15*L[:,None,None]*rng.uniform(.5,1.5,(nb,1,1)))-.10*W[:,None,None]*vv[None,None]**2],-1).reshape(nb,-1,3); s.jd=rng.normal(0,.13,(nb,1))
        cb=lerp(np.tile(BR*1.05,(nb,1)),WH,sm(hw+rng.normal(0,.10,nb),.40,.62)); cb*=rng.lognormal(0,.16,(nb,1)); s.bm=s.fmesh('contour',nb,ns,nv,cb,q,vv)
        s.hv=np.where(X[:,1]<-.33)[0]; s.hr=X[s.hv]; import bmesh; bm=bmesh.new(); bmesh.ops.create_uvsphere(bm,u_segments=24,v_segments=16,radius=1); E=np.array([v.co[:] for v in bm.verts]); FE=[[v.index for v in f.verts] for f in bm.faces]; FE=[f if len(f)==4 else f+[f[-1]] for f in FE]; tr=[tuple(dict.fromkeys(f)) for f in FE]; bm.free(); s.eyes=[]
        for sg in(1,-1):
            q_=ey[ey[:,0]*sg>0]; c_=q_.mean(0)+np.array([-sg*.0022,0,0]); ax_=np.array([sg*.90,-.42,.05]); ax_/=np.linalg.norm(ax_); dd=E@ax_; em=bpy.data.meshes.new('eeye'); em.from_pydata(E.tolist(),[],tr); em.shade_smooth(); mm,tt,bb,_=mat('eeye'); tt.set(bb,'Base Color',tt.add('ShaderNodeAttribute',{'attribute_name':'col'}).outputs[0]); bb.inputs['Roughness'].default_value=.08; bb.inputs['Coat Weight'].default_value=1; em.materials.append(mm); attr(em,'col','FLOAT_COLOR','POINT',np.c_[np.where((dd>.88)[:,None],[.003,.003,.003],np.where((dd>.55)[:,None],[.62,.42,.07],[.02,.016,.012])),np.ones(len(E))]); shutter(link(bpy.data.objects.new('eeye',em))); s.eyes.append((em,E*.0088+c_))
        # ---- wings and tail: planform -> 3-D through smoothing splines
        F=[]
        for sg in(1,-1):
            i=np.where((X[:,0]*sg>.09)&(X[:,1]<.17)&(X[:,1]>-.33))[0]; F.append((sg,i,*s.wing(sg)))
        i=np.where((X[:,1]>.10)&(ax<.25)&(X[:,2]>-.16))[0]; F.append((0,i,*s.tail()))
        for sg,i,G,core in F:
            pts,h=G['p'],G['h']; e=.004; ops=[tps(X[i][:,:2],pts+np.array(o_),.004) for o_ in((0,0),(e,0),(0,e))]; me=s.fmesh('fe%d'%sg,None,None,None,G['c'],None,None,G); s.parts.append((me,i,ops,h,G['z']))
            if core is not None:
                p,h,Fc=core; ops=[tps(X[i][:,:2],p+np.array(o_),.004) for o_ in((0,0),(e,0),(0,e))]; m2,t2,b2,_=mat('core'); b2.inputs['Base Color'].default_value=(*BR*.8,1); b2.inputs['Roughness'].default_value=.8; me=mesh('core',np.c_[p,h],Fc,m2); shutter(link(bpy.data.objects.new('core',me))); s.parts.append((me,i,ops,h,np.zeros(len(h))))
    def nrm(s,V):
        Q=s.Q; fn=np.cross(V[Q[:,2]]-V[Q[:,0]],V[Q[:,3]]-V[Q[:,1]]); N=np.zeros_like(V)
        for a in range(3): N[:,a]=sum(np.bincount(Q[:,k],fn[:,a],len(V)) for k in range(4))
        return N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-12)
    def fmesh(s,name,nb,ns,nv,c,q,vv,G=None):
        if G is None:
            g=np.arange(ns*nv).reshape(ns,nv); f=np.stack([g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]],-1).reshape(-1,4); FA=(f[None]+np.arange(nb)[:,None,None]*ns*nv).reshape(-1,4); sv=np.stack([np.broadcast_to(q[None,:,None],(nb,ns,nv)),np.broadcast_to(vv[None,None],(nb,ns,nv)),np.broadcast_to(s.rng.random((nb,1,1)),(nb,ns,nv))],-1).reshape(-1,3); C=np.repeat(c,ns*nv,0); n=len(sv)
        else: FA,sv,C,n=G['F'],G['sv'],c,len(G['p'])
        me=mesh(name,np.zeros((n,3)),FA,s.fm); attr(me,'sv','FLOAT_VECTOR','POINT',sv); attr(me,'col','FLOAT_COLOR','POINT',np.c_[C,np.ones(n)]); shutter(link(bpy.data.objects.new(name,me))); return me
    def build(s,L):
        """L: list of feather dicts -> planform points, height above surface, quads"""
        P,H,Z,F,SV,C=[],[],[],[],[],[]; o=0; rng=s.rng
        for d in L:
            ns,nv=d.get('ns',8),d.get('nv',5); q=np.linspace(0,1,ns); v=np.linspace(-1,1,nv); a=d['a']+d.get('cv',0)*q; dl=d['L']/(ns-1); st=np.stack([np.cos(a),np.sin(a)],1)*dl; c=np.array(d['r'])+np.r_[np.zeros((1,2)),np.cumsum(st[:-1],0)]; nn=np.stack([-np.sin(a),np.cos(a)],1)
            prof=np.interp(q,*d.get('prof',([0,.12,.4,.78,.9,.965,1],[.25,.75,1,.97,.78,.46,.10]))); lead,trail=d.get('asy',(1.,1.)); sd=d.get('sd',1); w=np.where(v*sd<0,lead,trail); jag=1+d.get('jag',.03)*rng.normal(0,1,(ns,nv))*np.abs(v)
            if d.get('split') and rng.random()<.55: k=rng.integers(ns//2,ns-2); jag[k,-1 if sd>0 else 0]*=.90
            off=v[None]*w[None]*(d['w']*prof)[:,None]*jag; p=c[:,None]+nn[:,None]*off[...,None]-np.stack([np.cos(a),np.sin(a)],1)[:,None]*(np.abs(v)[None,:,None]*d['w']*.35*(1-prof[:,None,None]*0)*-.6)*0
            h=d['h']+d.get('up',0)*q[:,None]**2.2+d.get('tilt',0)*v[None]*sd-d.get('cam',.05)*d['w']*(v[None]**2)*d.get('side',1)+d.get('lift',0)*q[:,None]*d['L']*d.get('side',1); h=np.broadcast_to(h,(ns,nv))
            g=o+np.arange(ns*nv).reshape(ns,nv); F.append(np.stack([g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]],-1).reshape(-1,4)); P.append(p.reshape(-1,2)); H.append(h.ravel()); Z.append(np.zeros(ns*nv)); r=rng.random(); SV.append(np.stack([np.repeat(q,nv),np.tile(v,ns),np.full(ns*nv,r)],1)); cc=np.tile(np.array(d['c'])*rng.lognormal(0,d.get('var',.14)),(ns*nv,1)); 
            if 'c2' in d: cc=lerp(cc,np.array(d['c2']),np.repeat(sm(q,*d['cx']),nv))
            C.append(cc); o+=ns*nv
        return dict(p=np.concatenate(P),h=np.concatenate(H),z=np.concatenate(Z),F=np.concatenate(F),sv=np.concatenate(SV),c=np.concatenate(C))
    @staticmethod
    def lead(x): return np.interp(x,[.06,.13,.28,.46,.60,.74,.84],[-.235,-.255,-.262,-.300,-.272,-.236,-.205])
    @staticmethod
    def thick(x,u): return np.interp(x,[.05,.3,.6,.86],[.040,.026,.015,.005])*np.sqrt(np.clip(u,0,1))*(1-np.clip(u,0,1))**1.1*2.1
    def wing(s,sg):
        rng=s.rng; L=[]; R=math.radians; chord=.30
        def ad(x,y,a,**k): L.append(dict(r=(x*sg,y),a=a if sg>0 else math.pi-a,sd=sg,**k))
        # primaries 1..10, outer ones emarginated into separated fingers
        for i in range(10):
            u=i/9; x,y=.485+.235*u,-.175-.035*u; a=R(80*(1-u)**1.12+3*u); Ln=np.interp(i,[0,3,6,8,9],[.355,.405,.47,.465,.405])*rng.uniform(.985,1.015); fing=i>=4
            pr=([0,.1,.42,.54,.66,.9,.97,1],[.3,.8,1,.92,.62,.56,.38,.10]) if fing else ([0,.12,.5,.84,.92,.97,1],[.3,.8,1,.96,.78,.48,.10])
            ad(x,y,a,L=Ln,w=.037,prof=pr,asy=(.42,1.18),cv=R(-3+9*(1-u)),h=.0015*i,tilt=-.0045,up=.075*sm(np.array(float(i)),3,9)+.012,c=DK*rng.uniform(.9,1.15),ns=26,nv=9,jag=.025,split=1,cam=.10)
        for i in range(15):
            u=i/14; x=.475-.365*u; ad(x,-.150+.05*u,R(84+9*u),L=.335-.035*u+rng.normal(0,.004),w=.034,asy=(.7,1.1),cv=R(4),h=-.0012*i-.001,tilt=-.004,up=-.012,c=lerp(DK,BR,.45+.4*u),ns=18,nv=7,split=1,cam=.10)
        # coverts, rear row first; both surfaces
        for side in(1,-1):
            rows=[(.60,.150,.027),(.47,.120,.025),(.36,.096,.022),(.27,.078,.0195),(.19,.062,.017),(.125,.050,.0145),(.07,.041,.0125),(.028,.033,.0105),(.0,.026,.009)]
            for j,(uy,ln,wd) in enumerate(rows):
                x=.07+rng.uniform(0,.01); xe=.845-.10*uy
                while x<xe:
                    c_=np.interp(x,[0,.5,.86],[chord,chord*.92,chord*.42]); y=float(s.lead(x))+uy*c_*.95+rng.normal(0,.0035); a=R(90-78*float(sm(np.array(x),.42,.86))+(-8 if x<.3 else 0))+rng.normal(0,.055); k=np.interp(x,[0,.6,.86],[1,.95,.72])*rng.uniform(.9,1.1); c=lerp(BR*1.25,DK*1.3,.3*uy+.25*float(sm(np.array(x),.5,.8))) if side>0 else lerp(BR*1.5,DK*1.6,.4*uy)
                    if rng.random()<.05: c=c*1.6+.012
                    ad(x,y,a,L=ln*k,w=wd*k,h=side*(float(s.thick(x,uy*.95))+.0015+.0009*(len(rows)-j)),side=side,lift=.035,cam=.22,tilt=side*rng.normal(0,.0008),up=0,c=c,var=.20,ns=8,nv=5,jag=.045); x+=wd*k*1.12
            # alula
        for i in range(3): ad(.50+.012*i,-.285+.008*i,R(20+7*i),L=.15-.02*i,w=.015,asy=(.5,1.1),h=.016-.002*i,c=DK*1.1,ns=12,nv=5,lift=.02)
        G=s.build(L); nx,nu=40,9; xs=np.linspace(.05,.84,nx); us=np.r_[np.linspace(1,0,nu)**1.6,np.linspace(0,1,nu)[1:]**1.6]; sd=np.r_[np.ones(nu),-np.ones(nu-1)]; ch=np.interp(xs,[0,.5,.86],[chord,chord*.92,chord*.42])*.62
        p=np.stack([np.broadcast_to(xs[:,None]*sg,(nx,len(us))),s.lead(xs)[:,None]+.004+us[None]*ch[:,None]],-1).reshape(-1,2); h=(s.thick(xs[:,None],us[None]*.62)*sd[None]*.93).ravel(); g=np.arange(nx*len(us)).reshape(nx,-1); return G,(p,h,np.stack([g[:-1,:-1],g[1:,:-1],g[1:,1:],g[:-1,1:]],-1).reshape(-1,4))
    def tail(s):
        L=[]; rng=s.rng
        for i in np.argsort(-np.abs(np.arange(12)-5.5)):
            u=(i-5.5)/5.5; L.append(dict(r=(.030*u,.115),a=math.radians(90-25*u),L=.325-.035*abs(u),w=.031,asy=(.8,1.) if abs(u)>.1 else(1,1),sd=1 if u>0 else -1,cv=math.radians(3*u),h=.0016*(6-abs(i-5.5)),tilt=-.003,c=WH*rng.uniform(.88,1.),var=.05,c2=WH*.86,cx=(.8,1),ns=18,nv=7,split=1,cam=.10))
        for side in(1,-1):
            for j,(y,ln,wd) in enumerate([(.17,.11,.022),(.135,.10,.021),(.10,.09,.020)]):
                for x in np.linspace(-.055,.055,7)*(1+.25*y/.17): L.append(dict(r=(x+rng.normal(0,.003),y+rng.normal(0,.005)),a=math.radians(90)-x*3.2,L=ln*rng.uniform(.9,1.1),w=wd,h=side*(.010+.0025*j),side=side,lift=.02,cam=.2,c=lerp(BR,WH,.85 if j==0 else(.45 if j==1 else .0)),var=.15,ns=8,nv=5))
        return s.build(L),None
    def pose(s,PA,PB):
        for nm,P in(('pA',PA),('pB',PB)):
            V=s.M@P; N=s.nrm(V); attr(s.me,nm,'FLOAT_VECTOR','POINT',V); r=np.einsum('ij,ijk->ik',s.bw,V[s.bq]); nn=np.einsum('ij,ijk->ik',s.bw,N[s.bq]); nn/=np.linalg.norm(nn,axis=1,keepdims=True)
            bk=P[63]-P[53]; bk/=np.linalg.norm(bk); D=bk-(nn@bk)[:,None]*nn; D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-9; B=np.cross(nn,D); D=D+B*s.jd; D/=np.linalg.norm(D,axis=1,keepdims=True); B=np.cross(nn,D); H=r[:,None]+s.bl[...,0:1]*D[:,None]+s.bl[...,1:2]*B[:,None]+s.bl[...,2:3]*nn[:,None]; attr(s.bm,nm,'FLOAT_VECTOR','POINT',H.reshape(-1,3))
            for me,i,ops,h,z in s.parts: a,bx,by=[o@P[i] for o in ops]; n_=np.cross(bx-a,by-a); n_/=np.linalg.norm(n_,axis=1,keepdims=True)+1e-12; attr(me,nm,'FLOAT_VECTOR','POINT',a+n_*h[:,None])
        for em,E in s.eyes:
            for nm,P in(('pA',PA),('pB',PB)): R,t=rigid(s.hr,P[s.hv]); attr(em,nm,'FLOAT_VECTOR','POINT',E@R.T+t)
            em.update_tag()
        for me in [s.me,s.bm]+[p[0] for p in s.parts]: me.update_tag()
if __name__=='__main__':
    sc=reset(1400,900,24); sky(-60,35,.12); sun(150,38,5.,(1,.9,.78),1.); b=Eagle(); P=b.A[b.flat]*b.sc; which=sys.argv[1] if len(sys.argv)>1 else 'top'
    b.pose(P,P); cam=camera(*{'top':((0,-.2,3.4),(0,0,0)),'bot':((.3,-1.2,-3.0),(0,0,0)),'q':((1.0,-1.6,.75),(.10,-.05,0)),'head':((-.75,-.95,.16),(0,-.32,0))}[which],{'top':50,'bot':50,'q':50,'head':90}[which],16,3); sc.frame_set(1)
    try: sc.render.image_settings.media_type='IMAGE'
    except Exception: pass
    sc.render.image_settings.file_format='PNG'; render(S+f'/prev/ea_{which}.png')
