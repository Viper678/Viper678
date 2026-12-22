import rasterio,sys,numpy as np
from rasterio.windows import from_bounds
from PIL import Image
out=sys.argv[1]; ims=[]
for date in sys.argv[2:]:
    y,m=date[6+0:].split('_')[1][:4],int(date.split('_')[2][4:6])
    y=date.split('_')[2][:4]
    u=f'/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/12/T/WP/{y}/{m}/{date}/TCI.tif'
    try:
        with rasterio.open(u) as s:
            w=from_bounds(504000,4828000,534000,4858000,s.transform); a=s.read(window=w,boundless=True,fill_value=0,out_shape=(3,500,500))
        ims.append(np.moveaxis(a,0,-1)); print(date,a.mean())
    except Exception as e: print(date,e)
Image.fromarray(np.concatenate([np.concatenate(ims[i:i+4],1) for i in range(0,len(ims)//4*4,4)],0)).save(out)
