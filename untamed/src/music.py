import sys,numpy as np,soundfile as sf; sys.path.insert(0,__import__('os').environ['WS']+'/src')
from scipy.signal import butter,sosfilt,fftconvolve,lfilter; from edl import *
SR=48000; ev,N=starts(); D=N/24.; n=int((D+3)*SR); rng=np.random.default_rng(1); dry=np.zeros((n,2)); wet=np.zeros((n,2)); F=lambda f:f/24.
def at(name,k=0): return [F(e[0]) for e in ev if e[1]==name][k]
def bp(x,lo,hi,o=2): return sosfilt(butter(o,[lo,hi],'band',fs=SR,output='sos'),x)
def lp(x,f,o=2): return sosfilt(butter(o,f,'low',fs=SR,output='sos'),x)
def hp(x,f,o=2): return sosfilt(butter(o,f,'high',fs=SR,output='sos'),x)
def put(x,t,g=1.,pan=0.,rv=.3):
    i=int(t*SR); 
    if i>=n: return
    x=x[:n-i]; l,r=np.cos((pan+1)*np.pi/4),np.sin((pan+1)*np.pi/4); s=np.stack([x*l,x*r],1)*g*1.3; dry[i:i+len(x)]+=s*(1-rv*.5); wet[i:i+len(x)]+=s*rv
def env(m,a,r): e=np.ones(m); a_,r_=int(a*SR),int(r*SR); e[:a_]*=np.linspace(0,1,a_)**1.5; e[-r_:]*=np.linspace(1,0,r_)**1.8; return e
mid=lambda m:440*2**((m-69)/12)
def pluck(m,dur,br=.5,bend=0.,vib=0.,pos=.18):
    """steel string: Karplus-Strong + body resonances"""
    f=mid(m); P=int(SR/f); L=int(dur*SR); ex=rng.uniform(-1,1,P); ex=lfilter([1-br*.0+0],[1],ex); ex=lp(np.tile(ex,2),1500+5500*br,1)[P:]; c=int(P*pos); ex=ex-np.roll(ex,c); ex-=ex.mean(); fr=SR/f-P; b=np.zeros(L); b[:P]=ex; a=np.zeros(P+3); a[0]=1; g=.9965-.0012*(m-50)/12; s=.5; w=np.array([(1-fr)*s,(1-fr)*(1-s)+fr*s,fr*(1-s)]); a[P-1:P+2]-=0; den=np.zeros(P+2); den[0]=1; den[P-1]=-g*w[0]; den[P]=-g*w[1]; den[P+1]=-g*w[2]; y=lfilter([1],den,b)
    y=y+.55*bp(y,90,130)+.4*bp(y,190,240)
    if bend or vib:
        t=np.arange(L)/SR; r=2**((bend*np.exp(-t*9)+vib*np.sin(2*np.pi*5.2*t)*np.clip(t*1.5-.3,0,1))/12); y=np.interp(np.cumsum(r),np.arange(L),y)
    y=y*np.exp(-np.arange(L)/SR*.55); y[-2000:]*=np.linspace(1,0,2000); return y/(np.abs(y).max()+1e-9)
def bow(m,dur,a=1.2,r=1.5,br=1.,vib=.10):
    L=int(dur*SR); t=np.arange(L)/SR; y=0
    for d in(-.06,.0,.07):
        f=mid(m+d)*2**(vib*np.sin(2*np.pi*(4.9+d*6)*t+d*30)*np.clip(t-.6,0,1)/12); ph=np.cumsum(f)/SR+rng.random(); y=y+2*(ph%1)-1
    y=lp(y,min(900*br+mid(m)*2,9000),2); y=y+.6*bp(y,250,420)+.4*bp(y,700,1100)+.05*bp(rng.standard_normal(L),900,4000); return y*env(L,a,r)/3
def drum(f0,f1,dec,noise=.2,L=1.6):
    m=int(L*SR); t=np.arange(m)/SR; f=f1+(f0-f1)*np.exp(-t*26); y=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t/dec); y+=noise*lp(rng.standard_normal(m),2200)*np.exp(-t*45); return np.tanh(y*1.6)
def clap(): 
    m=int(.35*SR); y=np.zeros(m)
    for d in(0,.011,.019,.027): i=int((d+rng.uniform(0,.003))*SR); y[i:]+=np.exp(-np.arange(m-i)/SR*55)*rng.standard_normal(m-i)
    return bp(y,800,4200)*.8
def hit(): t=np.arange(int(4.5*SR))/SR; y=drum(110,34,.9,.5,4.5); y+=.35*lp(rng.standard_normal(len(t)),900)*np.exp(-t*3.2); return np.tanh(y*1.3)
# ---- ambience
w=rng.standard_normal((n,2)); t=np.arange(n)/SR; g=.5+.3*np.sin(t*.37+1)+.25*np.sin(t*.83)+.15*np.sin(t*1.9+2)
for c in(0,1): w[:,c]=bp(w[:,c],180,900,1)*.5*np.clip(g,.1,2)+bp(w[:,c],900,2600,1)*.16*np.clip(g-.35,0,2)
quiet=np.interp(t,[0,1,F(560),F(590),F(1010),F(1040),D-2,D+1],[0,1,1,.35,.35,1.1,.8,0]); dry+=w*.10*quiet[:,None]
beat=F(16); T0=F(32)
# ---- act 1: slide guitar over drone
for s_,d,m in((0,F(160),38),(F(160),F(208),38),(F(368),F(208),34)): put(bow(m,d+1.5,2.2,2.),T0+s_-.0*d,.12,-.2,.5); put(bow(m+12,d+1.5,3.,2.),T0+s_,.055,.25,.6)
mot=[(0,50,.2,0),(1,57,0,0),(2,62,0,0),(3,65,-1.,.18),(5,64,0,.1),(6,62,0,.15),(9,57,0,0),(10,60,-1.,.2),(12,55,0,0),(13,57,0,.18),(16,50,0,0),(17,57,0,0),(18,62,0,0),(19,69,-2.,.22),(21,67,0,.1),(22,65,0,.15),(24,62,0,.2),(26,46,0,0),(27,53,0,0),(28,58,0,0),(29,65,-1.,.2),(31,62,0,.15),(32.5,60,-1.,.18)]
for b,m,bd,v in mot: put(pluck(m,4.2,.55,bd,v),T0+b*beat+rng.normal(0,.008),.17 if m>54 else .20,.1 if m>54 else -.15,.45)
for k,e in enumerate([e for e in ev if e[2]=='card']): put(hit(),F(e[0]),.50+.10*k,0,.5)
# ---- act 2: stomp & strum
B0=F(576); nb=int((F([e[0] for e in ev if e[1]=='black'][1])-B0)/beat+.5); prog=[38,38,34,36]; chords={38:(50,57,62,65),34:(46,53,58,62),36:(48,55,60,64)}
for b in range(nb):
    bar=b//4; root=prog[bar%4]; q=b%4; tb=B0+b*beat; inten=.55+.45*b/nb
    if q in(0,2): put(drum(120,46,.32,.35),tb,.62*inten+.1,0,.28)
    if q==0: put(drum(80,38,.55,.2),tb,.35*inten,0,.3)
    if q in(1,3): [put(clap(),tb+rng.normal(0,.006),.16*inten,p,.4) for p in(-.6,0,.6)]
    if b>=8: put(drum(190,88,.16,.3),tb+beat*.75,.26*inten,.35,.3); put(drum(160,70,.2,.3),tb+beat*.5 if q==3 else tb+beat*.25,.22*inten,-.35,.3)
    for h in range(4):
        m=chords[root][[0,2,1,3][h] if q%2==0 else [0,1,2,1][h]]; put(pluck(m,.9,.75),tb+h*beat/4+rng.normal(0,.004),(.16 if h==0 else .10)*(.7+.5*inten),-.25 if h%2 else .25,.2)
    for h in range(4): x=hp(rng.standard_normal(int(.07*SR)),5000)*np.exp(-np.arange(int(.07*SR))/SR*60); put(x,tb+h*beat/4,.028*inten*(1.4 if h==2 else 1),.5,.1)
    if q==0: put(bow(root,beat*4+.6,.15,.6,1.3),tb,.17*inten,-.1,.35); put(bow(root+12,beat*4+.6,.2,.6,1.5),tb,.10*inten,.2,.4); put(bow(root+19 if root!=34 else root+19,beat*4+.6,.3,.6,1.6),tb,.065*inten,-.4,.5)
mel=[(8,62,2),(10,65,1),(11,67,1),(12,69,3),(15,67,1),(16,65,2),(18,62,2),(20,60,2),(22,64,2),(24,69,3),(27,72,1),(28,74,4)]
for b,m,l in mel:
    if b<nb: put(bow(m,l*beat+.4,.12,.4,1.8,.22),B0+b*beat,.085,.15,.55); put(bow(m-12,l*beat+.4,.12,.4,1.6,.15),B0+b*beat,.07,-.2,.5)
rs=B0+(nb-4)*beat; L=int(4*beat*SR); tt=np.arange(L)/SR; r=bp(rng.standard_normal(L),500,6000)*(tt/tt[-1])**2.5; put(r,rs,.30,0,.3)
for k in range(32): put(drum(200,95,.10,.6,.5),rs+k*beat/8,.05+.28*(k/32)**1.5,rng.uniform(-.4,.4),.25)
bt=B0+nb*beat; put(hit(),bt,.85,0,.8)
# ---- sfx
def rumble(dur,rate,g_):
    m=int(dur*SR); y=np.zeros(m); k=0
    for tt_ in np.arange(0,dur-.2,1/rate): 
        h=drum(rng.uniform(70,110),rng.uniform(38,60),.07,.5,.3)*rng.uniform(.3,1); i=int((tt_+rng.uniform(0,.03))*SR); y[i:i+len(h)]+=h[:m-i]
    return (y+.25*lp(rng.standard_normal(m),160)*3)*env(m,.5,.5)*g_
for e in ev:
    T=F(e[0]); L_=F(e[3])
    if e[1]=='horses' : put(rumble(L_+.4,17,1.),T-.1,.17,0,.15)
    if e[1]=='bison': put(rumble(L_+.4,34,1.),T-.1,.21,0,.18)
    if e[1]=='wolf': 
        for q in np.arange(0,L_,.31): x=bp(rng.standard_normal(int(.18*SR)),250,3200)*np.exp(-np.arange(int(.18*SR))/SR*22); put(x,T+q,.10,rng.uniform(-.2,.2),.15)
    if e[1]=='bear': m=int((L_+.6)*SR); x=(bp(rng.standard_normal(m),350,2600)*(.8+.25*np.sin(np.arange(m)/SR*3.1))+.5*lp(rng.standard_normal(m),400)); put(x*env(m,.3,.5),T-.1,.11,0,.2); [put(bp(rng.standard_normal(int(.5*SR)),600,5000)*np.exp(-np.arange(int(.5*SR))/SR*7)*np.minimum(1,np.arange(int(.5*SR))/SR*40),T+q,.13,rng.uniform(-.4,.2),.25) for q in(.15,.75,1.3,1.95)]
    if e[1]=='bearhead' and e[3]>20:
        m=int(1.5*SR); tt=np.arange(m)/SR; f=62+14*np.sin(tt*3); y=np.sin(2*np.pi*np.cumsum(f)/SR); am=.5+.5*np.sign(np.sin(2*np.pi*27*tt+2*np.sin(tt*9))); y=np.tanh((2*((np.cumsum(f)/SR)%1)-1)*2)*(.35+.65*lp(am,90)); y=bp(y+.4*rng.standard_normal(m)*am,90,1100); y=y+.8*bp(y,300,520); put(y*env(m,.35,.7),T+.5,.55,0,.4)
    if e[1]=='eagle':
        for q,g_ in((.7,1.),(1.05,.8),(1.36,.6)): m=int(.42*SR); tt=np.arange(m)/SR; f=2900-1500*tt+260*np.sin(2*np.pi*13*tt); y=np.sin(2*np.pi*np.cumsum(f)/SR)+.4*np.sin(4*np.pi*np.cumsum(f)/SR); y=y*(1+.5*rng.standard_normal(m)*.5); put(bp(y,1500,7000)*env(m,.03,.25),T+q,.045*g_,-.3,.85)
    if e[1]=='elkhead':
        m=int(1.95*SR); tt=np.arange(m)/SR; f=np.interp(tt,[0,.25,.6,1.25,1.7,1.95],[330,620,1180,1420,900,480])*(1+.006*np.sin(2*np.pi*6*tt)); ph=2*np.pi*np.cumsum(f)/SR; y=np.sin(ph)+.35*np.sin(2*ph)+.14*np.sin(3*ph)+.10*bp(rng.standard_normal(m),900,3500); put(y*env(m,.18,.35),T+.05,.13,.1,.8)
def howl(dur,f0,f1,g_):
    m=int(dur*SR); tt=np.arange(m)/SR/dur; f=np.interp(tt,[0,.12,.22,.62,.8,1.],[f0,f1*.93,f1,f1*.985,f1*.86,f0*.95])*(1+.007*np.sin(2*np.pi*5.1*tt*dur)*np.clip(tt*3-.6,0,1)); ph=2*np.pi*np.cumsum(f)/SR; y=sum(a*np.sin(k*ph+k) for k,a in((1,1.),(2,.55),(3,.22),(4,.10),(5,.05))); y=y+.10*bp(rng.standard_normal(m),500,2200); return y*env(m,.35,1.)*g_
TH=at('howl'); put(howl(3.3,250,515,1.),TH+.75,.20,.1,.9); put(howl(2.8,220,430,1.),TH+3.0,.045,-.7,1.); put(howl(2.6,260,560,1.),TH+3.7,.030,.8,1.)
put(bow(38,F(104)+2,2.,2.),TH,.10,0,.6)
TT=at('title'); put(hit(),TT,1.0,0,.8); 
for k,m in enumerate((38,45,50,57,62,65,69)): put(pluck(m,5.5,.6,0,.06),TT+.05+k*.055,.17,-.3+.1*k,.5)
for m,p,g_ in((26,0,.18),(38,-.2,.16),(45,.2,.10),(50,-.4,.08),(57,.4,.06),(65,.1,.04)): put(bow(m,F(112)+3,.4,3.5,1.3),TT,g_,p,.6)
for b,m,bd,v in((4,69,-2.,.22),(5.5,67,0,.1),(6.5,65,0,.18),(8,62,0,.25),(9,50,0,0)): put(pluck(m,4.5,.5,bd,v),TT+b*beat,.15,.15,.6)
# ---- reverb + master
m=int(3.2*SR); ir=rng.standard_normal((m,2))*np.exp(-np.arange(m)/SR*2.1)[:,None]; ir[:int(.018*SR)]=0
for c in(0,1): ir[:,c]=lp(hp(ir[:,c],160),5200,1)
ir/=np.sqrt((ir**2).sum(0)); rv=np.stack([fftconvolve(wet[:,c],ir[:,c])[:n] for c in(0,1)],1); y=dry+rv*.55; y=np.stack([hp(y[:,c],28) for c in(0,1)],1)
e=np.sqrt(np.maximum(lp((y**2).mean(1),4,1),1e-9)); g=np.minimum(1,(.20/e)**.35*1.0); y=y*np.where(e>.20,g,1)[:,None]; y=np.tanh(y*1.55)*.92; y=y[:int(D*SR)]; fo=int(1.6*SR); y[-fo:]*=np.linspace(1,0,fo)[:,None]
y=y/np.abs(y).max()*.93; sf.write(sys.argv[1],y,SR); print('dur',D,'peak',np.abs(y).max(),'rms',np.sqrt((y**2).mean()))
for a,b in((0,8),(8,24),(24,39),(39,42),(42,54)): print(a,b,'rms %.3f'%np.sqrt((y[a*SR:b*SR]**2).mean()))
