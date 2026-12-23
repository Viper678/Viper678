"""Print stage: gives every shot the tonal range of a real photograph (5% black, 95% white), with a soft toe and shoulder.
Black and white points were measured per shot over its whole length, so the correction is constant and cannot flicker."""
import numpy as np
#          black  white  strength
PT=dict(dawn=(.035,.88,1.),elk=(.14,.83,1.),eagle=(.07,.82,.9),bear=(.095,.81,1.),bearhead=(.080,.70,.8),wolf=(.13,.835,.95),wolfeye=(.16,.80,.95),deer=(.12,.775,1.),horses=(.09,.83,1.),bison=(.10,.80,.85),elkhead=(.16,.82,.95))
def curve(lo,hi,k):
    x=np.linspace(0,1,256); y=(x-lo)/(hi-lo); t=.045; y=np.where(y<t,t*np.exp(np.clip((y-t)/t,-8,0)),y); s=.86; y=np.where(y>s,s+(1-s)*(1-np.exp(-(y-s)/(1-s)*.95)),y); mid=(.46-lo)/(hi-lo); g=np.log(.455)/np.log(np.clip(mid,.2,.8)); y=np.clip(y,0,1)**(1+.55*(g-1)); return x*(1-k)+y*k
LUT={}
def tone(img,shot):
    if shot not in PT: return img
    if shot not in LUT: LUT[shot]=curve(*PT[shot])
    a=img.astype('f4'); l=a@np.array([.114,.587,.299],'f4'); n=np.interp(l/255.,np.linspace(0,1,256),LUT[shot]).astype('f4')*255; ratio=a*(n/np.maximum(l,1))[...,None]; per=a+(n-l)[...,None]; return np.clip(.55*ratio+.45*per+.5,0,255).astype('u1')
