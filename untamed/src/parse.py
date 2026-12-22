import re,json,sys,glob,os,numpy as np
D='/home/user/dataarts/3-dreams-of-black/tests/asset_viewer/files/models/animals_uncompressed/'
out=sys.argv[1]
for n in "wolf elk deer moose bison bearBrown bearBlack eagle horse mountainlion fox vulture raven cow goat rabbit owl stork raccoon".split():
    s=open(D+n+'.js').read()
    s=re.sub(r'^//.*$','',s,flags=re.M)
    s=s[s.index('{'):s.rindex('}')+1]
    d=json.loads(s)
    F=d['faces']; i=0; quads=[]; tris=[]; uvs=d['uvs'][0] if d.get('uvs') else []
    faces=[];fuv=[];fc=[]
    while i<len(F):
        t=F[i]; i+=1; k=4 if t&1 else 3
        faces.append(F[i:i+k]); i+=k
        if t&2: i+=1
        if t&4: i+=1
        if t&8: fuv.append(F[i:i+k]); i+=k
        if t&16: i+=1
        if t&32: i+=k
        if t&64: fc.append(F[i]); i+=1
        if t&128: i+=k
    M=[np.array(m['vertices']).reshape(-1,3) for m in d['morphTargets']]
    M=[m for m in M if m.shape==M[0].shape]
    mc=[np.array(c['colors']).reshape(-1,3) for c in d.get('morphColors',[])]
    A=np.array(M,dtype=np.float32); A=np.stack([A[...,0],-A[...,2],A[...,1]],-1)  # z-up, facing -y
    lens=np.array([len(f) for f in faces]); 
    np.savez(f'{out}/{n}.npz',verts=A,loops=np.concatenate(faces),lens=lens,uv=np.array(uvs,dtype=np.float32).reshape(-1,2),uvloops=np.concatenate(fuv) if fuv else [],col=mc[0] if mc else np.zeros((len(faces),3)))
    nm=[m['name'] for m in d['morphTargets']]
    print(n,A.shape,'faces',len(faces),'quads',(lens==4).sum(),nm[0],'bbox',A[0].min(0).round(0),A[0].max(0).round(0), 'colors',mc[0].shape if mc else None)
