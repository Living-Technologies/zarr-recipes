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
    def __init__(self,shape, scale, target=(1.0, 1.0, 1.0)):
        w = shape[-1]
        h = shape[-2]
        d = shape[-3]
        s0 = numpy.array(scale)
        s1 = numpy.array(target)
        factor_values = s0/s1
        self.out_shape = (int(factor_values[0]*d), int(factor_values[1]*h), int(factor_values[2]*w))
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
    if len(data.shape)==4:
        data = numpy.array([data])

    data = numpy.rollaxis(data, 2, 1)
    print("in shape: ", data.shape)
    md = tf.imagej_metadata

    res_tag = tf.pages.get(0).tags["XResolution"]
    xy = res_tag.value[1]/res_tag.value[0]
    z = md["spacing"]
    #TODO find the translation
    translation = {"t" : 0, "c" : 0, "z" : 0, "y" : 0, "x" : 0 }
    scale = {"t" : 1, "c" : 1, "z" : z, "y" : xy, "x" : xy }
    return data, (translation, scale)


def loadZarrData(fname, scale = 0):
    #dask.config.set(workers=2)
    inpth = pathlib.Path(fname)

    ms = ngff_zarr.from_ngff_zarr(inpth)
    img = ms.images[scale]

    data = img.data
    xy = img.scale["x"]
    z = img.scale["z"]
    scales = { "z": z, "y" : xy, "x" : xy }
    print("loaded: ", data.shape)
    return data, (img.translation, img.scale)


class Predictor:
    def __init__(self):
        self.outpath = None
        self.dims = ["t", "c", "z", "y", "x"]
        self.translation = { k : 0 for k in self.dims }
        self.out_scales = {"t":1, "c":1, "z":1.0, "y":1.0, "x":1.0}
    def setOutpath(self, outpath):
        self.outpath = outpath

    def setChannels(self, channels):
        self.channels = channels

    def setOutScales(self, scales):
        self.out_scales = scales

    def setTransformations(self, original_translation, original_scales):
        self.in_scales = original_scales
        self.translation = {
            d : original_translation[d] + (self.out_scales[d] - original_scales[d])*0.5 for d in original_scales
            }
    def processData(self, data):
        print("predicting", data.shape, "channels", self.channels)
        first = 0
        last = data.shape[0]

        indexes = [i for i in range(first, last)]

        z = self.in_scales["z"]
        xy = self.in_scales["x"]

        target = [ self.out_scales[k] for k in self.out_scales ][-3:]

        scaler = ScaleImage( data.shape, (z, xy, xy), target=target ) #scale to 1um


        new_scales = self.out_scales

        model = models.CellposeModel( pretrained_model="cellpose_1787226175.3239937", gpu=True )
        anisotropy = new_scales["z"]/new_scales["x"]

        def torchit( block_id, model=model, data=data, anisotropy=anisotropy, scaler = scaler):
            #get scale version of image.
            simg = scaler.scale( numpy.array( data[ block_id[0], self.channels ] ) )
            y = model.eval(
                simg,
                z_axis=1,
                channel_axis=0,
                do_3D = True,
                anisotropy=anisotropy,
                normalize={"percentile": [1, 99]},
                flow3D_smooth = 0 )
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
        next_ms = ngff_zarr.to_multiscales( oi, chunks=(1, 1, *data.shape[2:]) )
        print("writing: ", self.outpath)
        ngff_zarr.to_ngff_zarr( self.outpath, next_ms, overwrite=False )



if __name__=="__main__":
    img_path = pathlib.Path(sys.argv[1])
    #dask.config.set(workers=2)
    if img_path.suffix == '.zarr':
        data, transforms = loadZarrData(img_path)
    else:
        data, transforms = loadTiffData(img_path)

    oname = img_path.stem.replace(" ", "_")
    opth = pathlib.Path( img_path.parent, "%s_cp-masks.zarr"%oname )


    predictor = Predictor()
    predictor.setChannels( slice(0,1) )
    predictor.setOutpath(opth)
    osc = dict(transforms[1])
    osc['x'] = osc['x']*1.
    osc['y'] = osc['y']*1.
    print(osc)
    predictor.setOutScales(osc)
    predictor.setTransformations( *transforms )
    predictor.processData(data)
