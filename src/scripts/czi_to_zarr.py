#!/usr/bin/env python3


import czifile
import sys, pathlib
import ngff_zarr
import numpy
import dask

czf = czifile.CziFile(sys.argv[1])
out = sys.argv[1].replace(".czi", ".zarr")
out = out.replace(" ", "_")
scns = czf.scenes()
d = scns.coords['X']
dx = (d[1] - d[0]) * 1e6

d = scns.coords['Y']
dy = (d[1] - d[0]) * 1e6

if 'Z' in scns.coords:
    d = scns.coords['Z']
    dz = (d[1] - d[0]) * 1e6
else:
    dz = 1

dims = ["t", "c", "z", "y", "x"]



translation = { k : 0 for k in dims }
new_scales = {"t":1, "c":1, "z":dz, "y":dy, "x":dx}
units = {"t":"seconds", "c":None, "z":"micron", "y":"micron", "x":"micron"}

if len(czf.scenes) == 1:
    arr = czf.asarray()
else:
    arr = numpy.array( [ czf.scenes[scn].asarray() for scn in czf.scenes ] )
dimkey = "".join(scns.dims)
print("input shape: %s %s", arr.shape, dimkey)

chunk = (1, 1, 128, 128, 128)

if dimkey == "CZYX":
    print("assuming czyx adding t")
    arr = numpy.reshape( arr, (1, *arr.shape))
if dimkey == "CYX":
    print("detected cyx adding t, z")
    if len(arr.shape) == 3:
        arr = numpy.reshape( arr, (1, arr.shape[0], 1, *arr.shape[1:] ) )
    else:
        print("\t - multiple scenes along time axis")
        arr = numpy.reshape( arr, (arr.shape[0], arr.shape[1], 1, arr.shape[2], arr.shape[3]) )
    chunk = (1, 1, 1, arr.shape[3], arr.shape[4])

oi = ngff_zarr.ngff_image.NgffImage(arr, dims=dims, translation=translation, scale=new_scales, axes_units=units)
next_ms = ngff_zarr.to_multiscales( oi, chunks = chunk )


print("created multiscales, writing to %s", out)

out_path = pathlib.Path(out)
if out_path.exists():
    print("zarr exists exiting.", out)
    sys.exit(1)
#print(oi)
#print(next_ms)

ngff_zarr.to_ngff_zarr(out, next_ms, version="0.5", compressor=ngff_zarr.codecs.codec_from_name( "blosc", 5 ) )
