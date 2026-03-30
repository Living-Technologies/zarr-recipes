#!/usr/bin/env python

import ngff_zarr
import cellpose
import numpy
from cellpose import models
import dask
import sys, pathlib
import skimage

import tifffile

class ScaleImage:
    def __init__(self,shape, scale):
        w = shape[-1]
        h = shape[-2]
        d = shape[-3]

        self.out_shape = (int(scale[0]*d), int(scale[1]*h), int(scale[2]*w))
    def getOutputShape( self ):
        return self.out_shape
    def scale(self, image):
        n_dims = image.ndim
        leave = n_dims - 3
        complete = (*image.shape[0:leave], *self.out_shape)
        return skimage.transform.resize(image, complete)

inline = False

def loadTiffData(fname):
    inpth = pathlib.Path(fname)

    tf = tifffile.TiffFile(fname)
    data = tf.asarray()
    data = numpy.rollaxis(data, 2, 1)
    print("in shape: ", data.shape)
    md = tf.imagej_metadata

    res_tag = tf.pages.get(0).tags["XResolution"]
    xy = res_tag.value[1]/res_tag.value[0]
    z = md["spacing"]

    return data, { "z": z, "y" : xy, "x" : xy }


def loadZarrData(fname):
    #dask.config.set(workers=2)
    inpth = pathlib.Path(fname)

    ms = ngff_zarr.from_ngff_zarr(inpth)
    img = ms.images[0]

    if inline:
        data = dask.array.from_zarr(pathlib.Path(inpth, ms.metadata.datasets[0].path ), inline = True)
    else:
        data = img.data
    xy = img.scale["x"]
    z = img.scale["z"]

    return data, { "z": z, "y" : xy, "x" : xy }


class Predictor:
    def __init__(self):
        self.outpath = None
        self.dims = ["t", "c", "z", "y", "x"]
        self.translation = { k : 0 for k in self.dims }

    def setOutpath(self, outpath):
        self.outpath = outpath

    def setChannels(self, channels):
        self.channels = channels

    def processData(self, data, scales):
        first = 0
        last = data.shape[0]

        indexes = [i for i in range(first, last)]

        z = scales["z"]
        xy = scales["x"]

        scaler = ScaleImage( data.shape, (z, xy, xy) ) #scale to 1um
        print("scales: ", xy, z)


        new_scales = {"t":1, "c":1, "z":1.0, "y":1.0, "x":1.0}
        model = models.CellposeModel( gpu=True )
        anisotropy = new_scales["z"]/new_scales["x"]

        def torchit( block_id, model=model, data=data, anisotropy=anisotropy, scaler = scaler):
            #get scale version of image.
            simg = scaler.scale( numpy.array( data[ block_id[0], self.channels ] ) )
            y = model.eval( simg, z_axis=1,channel_axis=0, do_3D = True, anisotropy=anisotropy, normalize={"percentile": [1, 99]} )
            #recover the time axis
            pred = numpy.expand_dims(y[0], (0, 1))
            return pred

        print("preparing")
        chunks = ( (1, )*len(indexes), 1,  *scaler.getOutputShape() )

        print(chunks)

        out = dask.array.map_blocks( torchit, dtype="uint16", chunks = chunks )
        print( "out stack: ", out.shape )

        oi = ngff_zarr.to_ngff_image(out, dims=self.dims, translation=self.translation, scale=new_scales)
        print("multiscales")
        next_ms = ngff_zarr.to_multiscales( oi, cache=False, chunks=(1, 1, *data.shape[2:]) )
        print("writing: ", self.outpath)
        ngff_zarr.to_ngff_zarr( self.outpath, next_ms, overwrite=False )



if __name__=="__main__":
    img_path = pathlib.Path(sys.argv[1])
    #dask.config.set(workers=2)
    if sys.argv[1].endswith('.zarr'):
        data, scales = loadZarrData(img_path)
    else:
        data, scales = loadTiffData(img_path)

    oname = img_path.stem.replace(" ", "_")
    opth = pathlib.Path( img_path.parent, "%s_cp-masks.zarr"%oname )


    predictor = Predictor()
    predictor.setChannels( slice(0,1) )
    predictor.setOutpath(opth)
    predictor.processData(data, scales)
