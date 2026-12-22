import OpenEXR,numpy as np
def read(p):
    with OpenEXR.File(p,separate_channels=True) as f:
        ch=f.channels(); ks=list(ch); 
        pre=[k for k in ks if k.endswith('R') and not k.endswith('.R') or k.endswith('.R')][0][:-1]
        return np.stack([ch[pre+c].pixels for c in 'RGB'],-1).astype('f4')
def aces(a): return np.clip(a*(2.51*a+.03)/(a*(2.43*a+.59)+.14),0,1)
