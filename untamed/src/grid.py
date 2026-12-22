import sys; from PIL import Image; import numpy as np
o=sys.argv[1]; c=int(sys.argv[2]); I=[Image.open(p).convert('RGB') for p in sys.argv[3:]]; w,h=I[0].size; R=Image.new('RGB',(w*c,h*((len(I)+c-1)//c)))
for i,x in enumerate(I): R.paste(x.resize((w,h)),((i%c)*w,(i//c)*h))
R.save(o)
