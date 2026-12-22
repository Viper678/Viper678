import sys,os,numpy as np,cv2; from PIL import Image,ImageDraw,ImageFont; from scipy.ndimage import gaussian_filter
sys.path.insert(0,__import__('os').environ['WS']+'/src'); W,H=1920,804; rng=np.random.default_rng(8)
def noise(ss,seed): r=np.random.default_rng(seed); t=sum(gaussian_filter(r.standard_normal((H,W)),s)*s for s in ss); return (t-t.mean())/t.std()
def text(s,font,size,track=0,y=H/2,x=W/2):
    f=ImageFont.truetype(f'fonts/{font}.ttf',size); im=Image.new('L',(W,H),0); d=ImageDraw.Draw(im); ws=[d.textlength(c,font=f) for c in s]; tot=sum(ws)+track*(len(s)-1); cx=x-tot/2
    for c,w in zip(s,ws): d.text((cx,y),c,font=f,fill=255,anchor='lm'); cx+=w+track
    return np.asarray(im).astype('f4')/255
GR=noise((.8,2,5),3); WEAR=np.clip((noise((1.,2.5,7),5)+1.75)/.35,0,1)
def scale(a,s): M=cv2.getRotationMatrix2D((W/2,H/2),0,s); return cv2.warpAffine(a.astype('f4'),M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def grain(x,f): g=np.random.default_rng(f).standard_normal((H,W,1)); g=cv2.GaussianBlur(g.astype('f4'),(0,0),.7)[...,None]; return np.clip(x*255+g*3.2+np.random.default_rng(f+9).random((H,W,1)),0,255).astype('u1')
def card(s,N,out):
    os.makedirs(out,exist_ok=True); t=text(s,'im-fell-english-sc-latin-400-normal',84,15)*(.35+.65*WEAR); v=.012+.018*np.clip(1-np.hypot(np.linspace(-1,1,W)[None],np.linspace(-1,1,H)[:,None]),0,1)
    for f in range(N):
        a=min(1,f/7.)*min(1,(N-1-f)/8.); T=scale(t,1+.035*f/N); gl=cv2.GaussianBlur(T,(0,0),14); base=v[...,None]*np.array([1.,.55,.42]); x=base+T[...,None]*np.array([.90,.83,.70])*a+gl[...,None]*np.array([.30,.12,.06])*a; Image.fromarray(grain(x,f)).save(f'{out}/{f:04d}.png',compress_level=1)
def art(howl):
    """two-ink wood-block print made from a rendered frame of the howl shot"""
    h=np.asarray(Image.open(howl).convert('RGB').resize((W,H))).astype('f4')/255; b=cv2.GaussianBlur(h,(0,0),1.6); g=cv2.GaussianBlur(h,(0,0),.9)[...,1]; ref=cv2.GaussianBlur(h,(0,0),40)[...,1]
    yy=np.linspace(0,1,H)[:,None]; ink=np.clip((.30-b[...,1])/.04,0,1)*(yy>.30); blade=np.clip((ref*.80-g)/.05,0,1)*(yy>.62); ink=np.maximum(ink,blade)
    m=cv2.morphologyEx((b[...,2]>.47).astype('u1'),cv2.MORPH_OPEN,np.ones((25,25))); n_,lb,st,_=cv2.connectedComponentsWithStats(m); i=1+np.argmax(st[1:,4]); x0,y0,ww=st[i,:3]; R=ww/2; sx,sy=x0+R,y0+R; print('sun',sx,sy,R); GX,GY=np.meshgrid(np.arange(W),np.arange(H)); disc=np.clip(R-np.hypot(GX-sx,GY-sy)+.5,0,1).astype('f4'); ink=ink.astype('f4')
    k=.80; M=np.array([[k,0,W/2-k*sx],[0,k,-12]],'f4'); wa=lambda a:cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REFLECT_101)
    ink=wa(ink); disc=wa(disc); ink=np.maximum(ink,np.clip((np.linspace(0,H,H)[:,None]-560)/20,0,1)); n_,lb,st,_=cv2.connectedComponentsWithStats((ink>.5).astype('u1')); big=1+np.argmax(st[1:,4]); ink=ink*cv2.dilate((lb==big).astype('u1'),np.ones((3,3)))
    top=H-1-np.argmin((ink>.5)[::-1],0); top=np.minimum(top+0,H-1); rg=np.random.default_rng(6); gr=Image.new('L',(W*2,H*2),0); d_=ImageDraw.Draw(gr); clump=np.interp(np.arange(W),np.linspace(0,W,60),rg.random(60)**1.6)
    for x in rg.integers(0,W,1500):
        if rg.random()>clump[x]*1.2 or top[x]<400: continue
        l=rg.uniform(16,62)*(.5+.7*clump[x]); b_=rg.normal(.12,.28); q=[(2*(x+b_*l*u*u),2*(top[x]+5-l*u)) for u in np.linspace(0,1,7)]
        for i_ in range(6): d_.line([q[i_],q[i_+1]],fill=255,width=max(1,4-i_//2))
    ink=np.maximum(ink,np.asarray(gr.resize((W,H),Image.LANCZOS)).astype('f4')/255); ink=np.clip((cv2.GaussianBlur(ink,(0,0),.7)-.42+noise((1.2,3),44)*.035)*7+.5,0,1); disc=np.clip((cv2.GaussianBlur(disc,(0,0),1.5)-.5+noise((1.5,4),45)*.04)*6+.5,0,1)
    X,Y=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,H)); pap=noise((1,3,9,40),21)*.020+noise((60,120),4)*.03; brush=gaussian_filter(np.random.default_rng(2).standard_normal((H,W)),(1.2,60)); brush=brush/brush.std()*.030
    red=np.array([.640,.062,.034])*(1.08-.55*np.clip(X**2*.8+Y**2*.5,0,1.2)+pap+brush)[...,None]; cream=np.array([.95,.80,.56])*(1+pap[...,None]); wear=np.clip((noise((1.2,3.5),31)+2.3)/.4,.25,1)[...,None]
    a=red*(1-disc[...,None]*wear)+cream*disc[...,None]*wear; iw=ink[...,None]*np.clip((noise((1,3),12)+2.7)/.4,.72,1)[...,None]; return a*(1-iw)+np.array([.030,.015,.013])*iw
def title(N,out,howl):
    os.makedirs(out,exist_ok=True); A=art(howl).astype('f4'); t=text('UNTAMED','rye-latin-400-normal',176,20,y=655)*np.clip((noise((1.,2.6,8),77)+2.0)/.35,.10,1)
    for f in range(N):
        s=1.035-.03*(1-np.exp(-f/30.)); a=np.clip((f+1)/3.,0,1); out_=np.clip((N-1-f)/18.,0,1); fl=.55*np.exp(-f/2.2); im=scale(A,s+.012*f/N); T=scale(t,s)[...,None]*a; x=im*(1-T)+np.array([.95,.84,.64])*T; x=(x+fl*np.array([1.,.55,.3])*(x*.9+.1))*out_
        dx,dy=(np.random.default_rng(f).normal(0,5.*np.exp(-f/3.),2)); x=np.roll(x,(int(dy),int(dx)),(0,1)); Image.fromarray(grain(x,f)).save(f'{out}/{f:04d}.png',compress_level=1)
def end(N,out):
    os.makedirs(out,exist_ok=True); w=.45+.55*WEAR; t=text('EVERY FRAME RENDERED IN CODE','im-fell-english-sc-latin-400-normal',50,9,y=355)*w; u=text('NO HUMANS   \u00b7   NO FOOTAGE   \u00b7   NO GENERATED VIDEO','im-fell-english-sc-latin-400-normal',30,6,y=432)*w
    for f in range(N):
        a=min(1,f/10.)*min(1,(N-1-f)/18.); b=np.clip((f-8)/10.,0,1)*min(1,(N-1-f)/18.); x=t[...,None]*np.array([.90,.83,.70])*a+u[...,None]*np.array([.74,.22,.14])*b+.006; Image.fromarray(grain(x,f)).save(f'{out}/{f:04d}.png',compress_level=1)
if __name__=='__main__':
    from edl import *
    ev,_=starts(); k=0; L={e[1]:e[3] for e in ev}
    if 'cards' in sys.argv:
        for e in ev:
            if e[2]=='card': card(e[1],e[3],f'out/card{k}'); k+=1
    if 'title' in sys.argv: title(L['title'],'out/title',sys.argv[2])
    if 'end' in sys.argv: end(L['end'],'out/end')
