import json
import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
import torch

from src import training as tr
from src.experiment import config_text,fingerprint
from src.evaluation import evaluate,inference
from src.imaging import ROOT,arrays,catalog
from src.preparation import split_version

def test_invalid_label(tmp_path):
    ct=tmp_path/"ct.nii"
    ref=tmp_path/"ref.nii"
    a=np.ones((4,5,6),np.uint8)
    nib.save(nib.Nifti1Image(a,np.eye(4)),ct)
    nib.save(nib.Nifti1Image(a*9,np.eye(4)),ref)
    with pytest.raises(ValueError,match="非法标签"):
        arrays(ct,ref)

def test_ras_lps(tmp_path):
    affine=np.array([[0,-2,0,10],[3,0,0,-20],[0,0,-4,30],[0,0,0,1]])
    a=np.zeros((3,4,5),np.int16)
    a[2,1,4]=99
    path=tmp_path/"fiducial.nii.gz"
    nib.save(nib.Nifti1Image(a,affine),path)
    itk=sitk.ReadImage(str(path))
    ras=nib.affines.apply_affine(affine,[2,1,4])
    np.testing.assert_allclose(itk.TransformIndexToPhysicalPoint((2,1,4)),ras*[-1,-1,1])
    assert itk.GetPixel((2,1,4))==99

def test_readonly_case():
    paths=next(iter(catalog().values()))
    before=[(p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
    for p in paths:
        nib.load(p).header.get_zooms()
    assert before==[(p.stat().st_size,p.stat().st_mtime_ns) for p in paths]

def test_stop_and_resume(tmp_path,monkeypatch):
    cfg={**tr.DEFAULT,"epochs":2,"size":32,"batch":2,"slices_per_case":4}
    org=nib.Nifti1Image(np.ones((32,32,4),np.uint8),np.eye(4))
    x=np.random.default_rng(42).normal(size=org.shape).astype("f4")
    y=(x>0).astype("u1")
    monkeypatch.setattr(tr,"arrays",lambda *args:(org,x,y))
    monkeypatch.setattr(tr,"catalog",lambda:{"a":(None,None),"b":(None,None),"c":(None,None)})
    monkeypatch.setattr(tr,"splits",lambda:{"train":["a","c"],"val":["b"]})
    approved=fingerprint(cfg)
    def run_dir(name,resume=None):
        p=tmp_path/name
        p.mkdir()
        (p/"config.yaml").write_bytes(config_text(cfg).encode("utf-8"))
        tr.atomic_json(p/"run_metadata.json",{"kind":"smoke","resume":resume,"split_sha256":split_version(),"authorized_config_sha256":approved})
        return p
    first=run_dir("first")
    save=tr.save_checkpoint
    def interrupted(path,state):
        save(path,state)
        if path.name=="last_checkpoint.pt":
            (first/"STOP").touch()
    monkeypatch.setattr(tr,"save_checkpoint",interrupted)
    tr.run_training(first,approved,"smoke")
    old=torch.load(first/"last_checkpoint.pt",weights_only=True)
    assert old["epoch"]==1 and old["optimizer"]["state"] and old["scaler"]
    monkeypatch.setattr(tr,"save_checkpoint",save)
    second=run_dir("resume",str(first/"last_checkpoint.pt"))
    tr.run_training(second,approved,"smoke")
    new=torch.load(second/"last_checkpoint.pt",weights_only=True)
    assert new["epoch"]==2
    assert len((second/"training_history.csv").read_text().splitlines())==3
    assert (second/"best_checkpoint.pt").exists()

def test_test_lock(tmp_path):
    (tmp_path/"run_metadata.json").write_text(json.dumps({"kind":"smoke"}))
    for confirmed in (True,False):
        with pytest.raises(ValueError,match="独立测试"):
            evaluate(tmp_path/"last_checkpoint.pt","test",confirmed)
    (tmp_path/"run_metadata.json").write_text(json.dumps({"kind":"baseline"}))
    with pytest.raises(ValueError,match="独立测试"):
        evaluate(tmp_path/"last_checkpoint.pt","test",False)


def test_inference_rejects_geometry_that_would_stretch_axial_anatomy(tmp_path):
    path=tmp_path/"rectangular.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((32,8,4),np.uint8),np.diag([1.,2.,1.,1.])),path)
    with pytest.raises(ValueError,match="物理轴位视野"):
        inference(path,tmp_path/"checkpoint_not_loaded.pt")

