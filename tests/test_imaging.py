import numpy as np
import nibabel as nib
import pytest
from src.imaging import plane, grid, catalog, voxel_ml

def test_files():
    paths=catalog()
    assert len(paths)==131 and all(a.is_file() and b.is_file() and a.name==b.name for a,b in paths.values())

def test_geometry():
    data=np.zeros((3,4,5),np.uint8)
    img=nib.Nifti1Image(data,np.diag([2,3,4,1]))
    img.header.set_xyzt_units("mm")
    assert voxel_ml(img)==pytest.approx(.024)
    with pytest.raises(ValueError):
        grid(img,nib.Nifti1Image(data,np.eye(4)))

def test_directions():
    a=np.zeros((3,4,5))
    a[-1,-1,-1]=1
    affine=np.diag([-2,-3,4,1])
    original=nib.Nifti1Image(a[::-1,::-1],affine)
    ras=np.asarray(nib.as_closest_canonical(original).dataobj)
    for view in ("轴位","冠状位","矢状位"):
        assert plane(ras,view,-1)[0,-1]==1

