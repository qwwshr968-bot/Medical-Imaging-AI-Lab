import numpy as np
import nibabel as nib
import pytest
from src.evaluation import metrics
from src.evaluation import surface
from scipy.spatial.distance import cdist
from src.preparation import restore

def test_known_metrics():
    a=np.zeros((4,4,4),bool)
    a[1,1,1]=1
    b=a.copy()
    b[1,2,1]=1
    m=metrics(a,b,np.eye(4))
    assert m["dice"]==pytest.approx(2/3) and m["iou"]==.5 and m["recall"]==.5

def test_distances_empty():
    a=np.zeros((4,4,4),bool)
    a[1,1,1]=1
    b=np.roll(a,1,axis=2)
    assert metrics(a,b,np.diag([1,2,3,1]))["hd95_mm"]==3
    assert np.isinf(metrics(a,b&False,np.eye(4))["hd95_mm"])
    empty=metrics(a&False,b&False,np.eye(4))
    assert empty["dice"]==1 and np.isnan(empty["precision"])

def test_inverse_space():
    raw=np.arange(24,dtype=np.uint8).reshape(2,3,4)
    aff=np.array([[0,-3,0,8],[2,0,0,-5],[0,0,-4,17],[0,0,0,1]])
    orig=nib.Nifti1Image(raw,aff)
    result=restore(np.asarray(nib.as_closest_canonical(orig).dataobj),orig)
    np.testing.assert_array_equal(result.dataobj,raw)
    np.testing.assert_allclose(result.affine,aff)

def test_anisotropic_surfaces_against_enumeration():
    rng=np.random.default_rng(42)
    a=rng.random((8,12,10))>.8
    b=rng.random(a.shape)>.9
    for shear in (0.,.2):
        affine=np.diag([.7,1.3,4.,1.])
        affine[0,1]=shear
        matrix=cdist(surface(a,affine),surface(b,affine))
        expected=np.percentile(np.r_[matrix.min(0),matrix.min(1)],95)
        assert metrics(a,b,affine)["hd95_mm"]==pytest.approx(expected,abs=1e-5)

def test_case_bootstrap_and_nonfinite():
    import pandas as pd
    from src.evaluation import summary
    frame=pd.DataFrame({m:[.5,.8,.9] for m in ["dice","iou","precision","recall","hd95_mm"]})
    frame.loc[0,"hd95_mm"]=np.inf
    frame.loc[1,"precision"]=np.nan
    result=summary(frame).set_index("metric")
    assert result.loc["dice","ci_low"]<=frame.dice.mean()<=result.loc["dice","ci_high"]
    assert result.loc["hd95_mm","infinite"]==1 and result.loc["precision","undefined"]==1
    assert np.isnan(result.loc["hd95_mm","ci_high"])

def test_annotation_comparison(tmp_path):
    from src.evaluation import compare
    values=np.zeros((8,9,10),np.uint8)
    values[2:4,3:7,1:4]=2
    img=nib.Nifti1Image(values,np.diag([1.,2.,3.,1.]))
    img.header.set_xyzt_units("mm")
    path=tmp_path/"manual.nii.gz"
    nib.save(img,path)
    result=compare(path,path,path)
    assert result["dice"]==1 and result["hd95_mm"]==0

