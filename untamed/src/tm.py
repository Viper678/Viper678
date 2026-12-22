import sys,numpy as np; from exr import *; from PIL import Image
a=read(sys.argv[1])*float(sys.argv[3]); print(a.mean((0,1)),np.percentile(a,[1,50,99])); Image.fromarray((aces(a)**(1/2.2)*255).astype('u1')).save(sys.argv[2])
