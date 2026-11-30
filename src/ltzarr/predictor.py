import ngff_zarr
import numpy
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

def loadTiffData(fname):
    inpth = pathlib.Path(fname)

    tf = tifffile.TiffFile(fname)
    data = tf.asarray()
    print(data.shape)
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
    inpth = pathlib.Path(fname)

    ms = ngff_zarr.from_ngff_zarr(inpth)
    img = ms.images[scale]

    data = img.data
    x = img.scale["x"]
    z = img.scale["z"]
    y = img.scale["y"]
    scales = { "z": z, "y" : y, "x" : x }
    print("loaded: ", data.shape)
    return data, (img.translation, img.scale)

class Labeller:
    def __call__(self, chunk):
        """
            Takes a chunk of data processes it and returns (c, z, y, x) and returns a
            labelled chunk, "z, y, x"
        """
        pass

class Predictor:
    def __init__(self):
        self.outpath = None
        self.dims = ["t", "c", "z", "y", "x"]
        self.translation = { k : 0 for k in self.dims }
        self.out_scales = {"t":1, "c":1, "z":1.0, "y":1.0, "x":1.0}
        self.suffix = "_x_masks"

    def loadInputData( self, img_path ):

        if img_path.suffix == '.zarr':
            data, transforms = loadZarrData(img_path)
        else:
            data, transforms = loadTiffData(img_path)
        oname = img_path.stem.replace(" ", "_")
        opth = pathlib.Path( img_path.parent, "%s%s.zarr"%(oname, self.suffix ) )
        self.setOutpath(opth)
        self.setInputTransformations( *transforms )
        self.input_data = data

    def getInputScales( self ):
        return self.in_scales

    def setLabeller( self, processor ):
        self.processor = processor

    def setOutpath(self, outpath):
        self.outpath = outpath

    def setChannels(self, channels):
        self.channels = channels
    def setSuffix(self, suffix):
        self.suffix = suffix

    def setOutScales(self, scales):
        self.out_scales = scales
        self.translation = {
            d : self.in_translation[d] + (self.out_scales[d] - self.in_scales[d])*0.5 for d in self.in_scales
            }

    def setInputTransformations(self, original_translation, original_scales):
        self.in_scales = original_scales
        self.in_translation = original_translation
    def run( self ):
        self.processData(self.input_data)

    def processData(self, data):
        print("predicting", data.shape, "channels", self.channels)
        first = 0
        last = data.shape[0]

        indexes = [i for i in range(first, last)]

        z = self.in_scales["z"]
        x = self.in_scales["x"]
        y = self.in_scales["y"]

        target = [ self.out_scales[k] for k in self.out_scales ][-3:]

        scaler = ScaleImage( data.shape, (z, y, x), target=target ) #scale to 1um


        new_scales = self.out_scales

        def torchit( block_id, data=data, scaler = scaler):
            #get scale version of image.
            simg = scaler.scale( numpy.array( data[ block_id[0], self.channels ]))
            labels = self.processor(simg)
            print(labels.shape)
            #recover the time axis
            pred = numpy.expand_dims(labels, (0, 1))
            return pred
        print(data.shape, scaler.getOutputShape())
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

