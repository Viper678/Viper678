import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, os
S=os.environ['WS']; D=S+'/work/animals/'
def load(n): return np.load(D+n+'.npz')
def edges_of(faces):
    e=set()
    for f in faces:
        for a,b in zip(f,list(f[1:])+[f[0]]): e.add((min(a,b),max(a,b)))
    return np.array(sorted(e))
def rings(E,n,k):
    A=sp.csr_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(n,n)); A=A+sp.eye(n); W=A.copy()
    for _ in range(k-1): W=W@A
    W=W.multiply(1/np.maximum(W.max(1).toarray(),1)); return sp.csr_matrix(W)
def proc(W,src,dst):
    # per-vertex rotation src->dst weighted neighbourhood
    s=np.asarray(W.sum(1)).ravel()[:,None]; cs=W@src/s; cd=W@dst/s
    M=np.stack([W@(src[:,[a]]*dst) for a in range(3)],1)/s[:,:,None]-cs[:,:,None]*cd[:,None,:]
    U,_,Vt=np.linalg.svd(M.transpose(0,2,1)); d=np.sign(np.linalg.det(U@Vt)); U[:,:,2]*=d[:,None]; return U@Vt
def tris(n): d=load(n); return d['loops'].reshape(-1,3) if (d['lens']==3).all() else None
_cache={}
def standing(name,cowframe=0):
    """species shape in the pose of the grazing cow (shared vertex correspondence)"""
    cow=load('cow')['verts'][cowframe]; d=load(name); A=d['verts'][:,:494]; F=[f for f in d['loops'].reshape(-1,3)] if name!='raccoon' else None
    full=d['verts']; T=np.array([f for f in F if max(f)<494]); E=edges_of(T.tolist()); W=rings(E,494,4)
    if name=='cow': return cow.copy(),T
    acc=np.zeros((len(E),3)); fr=range(0,len(A),1)
    for t in fr:
        X=A[t]; sc=np.ptp(cow[:,1])/np.ptp(X[:,1]); R=proc(W,cow,X)
        e=X[E[:,1]]-X[E[:,0]]; acc+=.5*(np.einsum('nji,nj->ni',R[E[:,0]],e)+np.einsum('nji,nj->ni',R[E[:,1]],e))
    acc/=len(A); m=len(E)
    G=sp.csr_matrix((np.r_[-np.ones(m),np.ones(m)],(np.r_[np.arange(m)]*1 if False else np.r_[np.arange(m),np.arange(m)],np.r_[E[:,0],E[:,1]])),(m,494))
    L=(G.T@G+1e-6*sp.eye(494)).tocsc(); X=np.stack([sla.spsolve(L,G.T@acc[:,a]) for a in range(3)],1)
    X[:,0]=X[:,0]-X[:,0].mean(); X[:,2]-=X[:,2].min(); X[:,1]-=X[:,1].mean(); return X.astype('f4'),T
def attach_extra(name,X):
    """antlers of elk/moose: rigidly follow head"""
    d=load(name); V=d['verts'][0]; E=edges_of(d['loops'].reshape(-1,3).tolist())
    if len(V)<=494: return X
    ex=V[494:]; c=ex.mean(0); r=np.linalg.norm(V[:494]-(ex[np.argmin(ex[:,2])]),axis=1); near=np.argsort(r)[:60]
    s=V[near]; q=X[near]; cs,cq=s.mean(0),q.mean(0); U,_,Vt=np.linalg.svd((s-cs).T@(q-cq)); R=(U@np.diag([1,1,np.sign(np.linalg.det(U@Vt))])@Vt).T
    return np.r_[X,((ex-cs)@R.T+cq)]
def tri2quad(X,T):
    import collections
    em=collections.defaultdict(list)
    for i,t in enumerate(T):
        for a,b in ((0,1),(1,2),(2,0)): em[tuple(sorted((t[a],t[b])))].append(i)
    N=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]]); N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-9
    c=[]
    for (a,b),fs in em.items():
        if len(fs)!=2: continue
        i,j=fs; o1=[v for v in T[i] if v not in(a,b)][0]; o2=[v for v in T[j] if v not in(a,b)]
        if not o2: continue
        o2=o2[0]; q=[a,o1,b,o2]; P=X[q]; bad=0
        for k in range(4):
            u=P[k-1]-P[k]; v=P[(k+1)%4]-P[k]; bad+=abs(u@v/(np.linalg.norm(u)*np.linalg.norm(v)+1e-9))
        c.append((bad+2.5*(1-N[i]@N[j]),i,j,a,b,o1,o2))
    c.sort(); used=set(); out=[]
    for s,i,j,a,b,o1,o2 in c:
        if i in used or j in used or s>2.2: continue
        used|={i,j}; t=list(T[i]); k=t.index(o1); t=t[k:]+t[:k]; out.append([t[0],t[1],o2,t[2]])
    out+= [list(t) for i,t in enumerate(T) if i not in used]; return [[int(v) for v in f] for f in out]
def catmull(faces,n):
    """returns (M sparse new x old, quads, parentface)"""
    E={};ef=[]
    for fi,f in enumerate(faces):
        for a,b in zip(f,f[1:]+f[:1]):
            k=(min(a,b),max(a,b))
            if k not in E: E[k]=len(E); ef.append([])
            ef[E[k]].append(fi)
    nf,ne=len(faces),len(E); r,c,v=[],[],[]
    def put(i,cols,w):
        for a in cols: r.append(i);c.append(a);v.append(w)
    vf=[[] for _ in range(n)]; ve=[[] for _ in range(n)]
    for fi,f in enumerate(faces):
        put(n+ne+fi,f,1/len(f))
        for a in f: vf[a].append(fi)
    for (a,b),i in E.items():
        ve[a].append((b,i));ve[b].append((a,i))
        if len(ef[i])==2:
            put(n+i,(a,b),.25)
            for fi in ef[i]: put(n+i,faces[fi],.25/len(faces[fi]))
        else: put(n+i,(a,b),.5)
    for a in range(n):
        k=len(ve[a]); bd=[(b) for b,i in ve[a] if len(ef[i])!=2]
        if k==0: put(a,[a],1)
        elif bd: 
            put(a,[a],.75 if len(bd)==2 else 1); 
            if len(bd)==2: put(a,bd,.125)
        else:
            put(a,[a],(k-3)/k+1/k)   # (F + 2R + (n-3)P)/n , R=avg edge mids -> P/2+b/2
            for b,i in ve[a]: put(a,[b],1/k/k)
            m=len(vf[a])
            for fi in vf[a]: put(a,faces[fi],1/k/m/len(faces[fi]))
    q=[];par=[]
    for fi,f in enumerate(faces):
        L=len(f)
        for k in range(L):
            a=f[k]; e1=E[tuple(sorted((a,f[(k+1)%L])))]; e0=E[tuple(sorted((a,f[k-1])))]; q.append([a,n+e1,n+ne+fi,n+e0]); par.append(fi)
    return sp.csr_matrix((v,(r,c)),(n+ne+nf,n)),q,np.array(par)
def subdiv(faces,n,lv):
    M=sp.eye(n,format='csr'); par=np.arange(len(faces)); 
    for _ in range(lv): m,faces,p=catmull(faces,n); M=m@M; n=m.shape[0]; par=par[p]
    return sp.csr_matrix(M,dtype='f4'),np.array(faces),par
def cyc(A,ph):
    """cyclic Catmull-Rom over frames"""
    n=len(A); x=(ph%1)*n; i=int(x); t=x-i; p=[A[(i+k)%n] for k in(-1,0,1,2)]
    return .5*((2*p[1])+(-p[0]+p[2])*t+(2*p[0]-5*p[1]+4*p[2]-p[3])*t*t+(-p[0]+3*p[1]-3*p[2]+p[3])*t**3)
# ---------- posing (all in the shared-topology index space; u = cow standing coords) ----------
def sm(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
COW,_T=standing('cow') if True else (None,None)
def legsets():
    c=COW; out={}
    # hoof clusters -> geodesic flood limited to z<78
    E=edges_of(load('cow')['loops'].reshape(-1,3).tolist())
    lo=c[:,2]<62
    for key,sx,fr in (('LF',1,0),('RF',-1,0),('LH',1,1),('RH',-1,1)):
        seed=(c[:,2]<20)&(np.sign(c[:,0])==sx)&((c[:,1]<30)==(fr==0)); m=seed.copy()
        for _ in range(40):
            n=m.copy(); a=m[E[:,0]]&lo[E[:,1]]&(np.sign(c[E[:,1],0]+0*sx)==sx); n[E[a,1]]=1; b=m[E[:,1]]&lo[E[:,0]]&(np.sign(c[E[:,0],0])==sx); n[E[b,0]]=1
            if (n==m).all(): break
            m=n
        out[key]=m
    return out
LEGS=legsets()
def leg_rig(X):
    rig={}; c=COW
    for k,m in LEGS.items():
        front=k[1]=='F'
        def cen(a,b): 
            s=m&(c[:,2]>=a)&(c[:,2]<=b); 
            return X[s].mean(0) if s.any() else None
        foot=X[m&(c[:,2]<4)].mean(0); fet=cen(6,17); 
        knee=cen(28,46) if front else cen(38,58)
        side=(np.sign(c[:,0])==(1 if k[0]=='L' else -1))
        yk=c[m&(c[:,2]>28),1].mean()
        top=side&(c[:,2]>85)&(c[:,2]<125)&(np.abs(c[:,1]-yk-(0 if front else -8))<28); hip=X[top].mean(0)
        # weights
        dy=np.abs(c[:,1]-yk); lat=(1-sm(dy,22,48))*sm(c[:,0]*(1 if k[0]=='L' else -1),2,14)
        w0=np.where(m,1,lat*(1-sm(c[:,2],58,118))); w1=np.where(m,1-sm(c[:,2],*((32,44) if front else (42,54))),0); w2=np.where(m,1-sm(c[:,2],8,15),0)
        rig[k]=dict(front=front,foot=foot,fet=fet,knee=knee,hip=hip,w=(w0,w1,w2))
    return rig
def rotx(P,piv,ang):
    """rotate about x axis through piv with per-vertex angle (rad); positive = foot goes toward -y (forward)"""
    d=P-piv; c,s=np.cos(ang),np.sin(ang); return np.stack([P[:,0],piv[1]+c*d[:,1]+s*d[:,2],piv[2]-s*d[:,1]+c*d[:,2]],1)
def r1(p,piv,a): return rotx(p[None],piv,np.array([a]))[0]
def ik(r,target):
    """angles a0,a1 so fetlock hits target (y,z)"""
    H,K,F=r['hip'][1:],r['knee'][1:],r['fet'][1:]; l1=np.linalg.norm(K-H); l2=np.linalg.norm(F-K)
    d=target-H; L=np.clip(np.linalg.norm(d),abs(l1-l2)*1.02,(l1+l2)*.9995)
    def ang(v): return np.arctan2(-v[0],-v[1])   # 0=down, + = forward(-y)
    base=ang(d); ca=np.clip((l1*l1+L*L-l2*l2)/(2*l1*L),-1,1); al=np.arccos(ca); sgn=1 if r['front'] else -1
    # front knee points forward, hock points backward
    a_up=base+sgn*al; kn=H+l1*np.array([-np.sin(a_up),-np.cos(a_up)]); a_lo=ang(H+d/np.linalg.norm(d)*L-kn)
    a0=a_up-ang(K-H); a1=(a_lo-ang(F-K))-a0; return a0,a1
def pose_leg(P,X,r,target,foot_ang):
    a0,a1=ik(r,target); w0,w1,w2=r['w']
    P=rotx(P,r['fet'],w2*(foot_ang-a0-a1)); P=rotx(P,r['knee'],w1*a1); return rotx(P,r['hip'],w0*a0)
def bend_neck(P,pitch=0,yaw=0,X=None,y0=-28,y1=-92,z0=70):
    """pitch>0 raises head. progressive rotation along neck."""
    c=COW; w=sm(-c[:,1],-y0,-y1)*sm(c[:,2],z0,z0+25); base=(X if X is not None else P)[:494]
    piv0=base[(np.abs(c[:,1]+45)<14)&(c[:,2]>95)].mean(0); piv1=base[(np.abs(c[:,1]+78)<12)&(c[:,2]>110)].mean(0)
    n=len(P); W=np.r_[w,np.ones(n-494)] if n>494 else w; h=np.r_[sm(-c[:,1],66,92)*sm(c[:,2],z0,z0+25),np.ones(n-494)]
    for piv,ww,f in ((piv1,h,.45),(piv0,W,.55)):
        P=rotx(P,piv,ww*pitch*f); a=ww*yaw*f; d=P-piv; P=np.stack([piv[0]+np.cos(a)*d[:,0]-np.sin(a)*d[:,1],piv[1]+np.sin(a)*d[:,0]+np.cos(a)*d[:,1],P[:,2]],1)
    return P
PH=dict(LH=0,LF=.25,RH=.5,RF=.75)
def walk(X,rig,ph,stride=.55,lift=.10,duty=.64,nod=.035,neck=0.,yaw=0.):
    """X standing verts (>=494). stride in leg lengths. returns verts; body advances stride*leg/duty per cycle"""
    P=X.copy(); L=np.mean([r['hip'][2] for r in rig.values()]); leg=P[:494]
    bob=.010*L*np.cos(4*np.pi*ph)-.022*L; Q=X.copy()
    Q=bend_neck(Q,neck+nod*np.sin(4*np.pi*ph+.8),yaw,X)
    out=Q; 
    for k,r in rig.items():
        p=(ph+PH[k])%1; S_=stride*L
        if p<duty: s=p/duty; y=(-.5+s)*S_; z=0; fa=.10*(s-.5)*-1+(-.5*sm(s,.82,1))
        else:
            s=(p-duty)/(1-duty); e=s-np.sin(2*np.pi*s)/(2*np.pi); y=(.5-e)*S_; z=lift*L*np.sin(np.pi*s)**1.0*(1.15-.3*s); fa=-.5-.6*np.sin(np.pi*s)+.6*s
        mid=r['fet'][1:]*0; mid[0]=.25*r['fet'][1]+.75*(r['hip'][1]+(.02 if r['front'] else .07)*L); mid[1]=r['fet'][2]
        tgt=np.array([mid[0]+y,mid[1]+z+(.03*L*max(0,-fa) if p<duty else .015*L)-bob])
        q=pose_leg(out[:494],X[:494],r,tgt,fa); out=np.r_[q,out[494:]]
    out=out.copy(); out[:,2]+=bob; sway=.012*L*np.sin(2*np.pi*ph); out[:,0]+=sway*np.clip(out[:,2]/L,0,1.2)
    # tail
    return out
def walk_advance(rig,stride=.55,duty=.64): return stride*np.mean([r['hip'][2] for r in rig.values()])/duty
