import rasterio,sys,numpy as np
from rasterio.warp import reproject,Resampling,transform_bounds
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
out=sys.argv[1]
# Teton range, UTM12N; region 512..532km E, 4835..4855km N approx (Grand Teton ~ 43.741,-110.802 => E516, N4843)
E0,N1,size,res=504000,4858000,30000,10
n=size//res; T=from_origin(E0,N1,res,res)
import concurrent.futures as cf
def dem():
    u='/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n44w111/USGS_13_n44w111.tif'
    dst=np.zeros((n,n),'f4')
    with rasterio.open(u) as s:
        b=transform_bounds('EPSG:32612',s.crs,E0,N1-size,E0+size,N1); w=from_bounds(*b,s.transform)
        a=s.read(1,window=w,boundless=True); 
        reproject(a,dst,src_transform=s.window_transform(w),src_crs=s.crs,dst_transform=T,dst_crs='EPSG:32612',resampling=Resampling.cubic)
    np.save(out+'/dem.npy',dst); print('dem',dst.min(),dst.max())
def img(tag,date):
    base=f'/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/12/T/{tag}/{date}/TCI.tif'
    with rasterio.open(base) as s:
        print(s.bounds,s.crs); w=from_bounds(E0,N1-size,E0+size,N1,s.transform); a=s.read(window=w,boundless=True,fill_value=0)
    np.save(out+f'/tci_{date}.npy',a); print(date,a.shape,a.mean())
dem()
