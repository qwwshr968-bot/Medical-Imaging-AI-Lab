"""Write an asymmetric physical-space phantom for visual acceptance."""
import nibabel as nib
import numpy as np
from src.imaging import ROOT,volume

def generate():
    shape=(40,48,32)
    coords=np.indices(shape)
    mask=np.zeros(shape,np.uint8)
    for code,center in [(1,(32,38,24)),(2,(7,9,6))]:
        distance=sum((axis-pos)**2 for axis,pos in zip(coords,center))
        mask[distance<16]=code
    affine=np.diag([1.,1.5,2.,1.])
    affine[:3,3]=[-20,-36,-32]
    for name,values in (("ct",mask.astype(np.int16)*100-50),("mask",mask)):
        path=ROOT/"outputs"/f"orientation_{name}.nii.gz"
        image=nib.Nifti1Image(values,affine).as_reoriented(np.array([[1,-1],[0,1],[2,-1]]))
        image.header.set_xyzt_units("mm")
        if not path.exists():
            nib.save(image,path)
        actual=nib.as_closest_canonical(volume(path))
        np.testing.assert_array_equal(actual.dataobj,values)
        np.testing.assert_allclose(actual.affine,affine)

if __name__=="__main__":
    generate()

