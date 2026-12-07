import numpy as np
import torch
from src.preparation import splits, partition, prepare, augment, sample
from src.imaging import catalog

def test_split():
    groups=splits()
    assert groups==partition(reversed(catalog()))
    ids=sum(groups.values(),[])
    assert len(set(ids))==131 and [len(v) for v in groups.values()]==[92,19,20]

def test_resize_and_augment():
    a=np.zeros((32,32,3),np.uint8)
    a[4:22,9:24,1]=2
    cfg=dict(size=64,hu=[0,2],rotation_deg=6,scale_delta=.08,intensity_delta=0,noise=0)
    x,y=prepare(a,a,[1],cfg)
    assert set(y.unique().tolist())=={0,1}
    x,y=augment(x,y,cfg)
    assert ((x>.5)==y.bool()).float().mean()>.98
    indices=sample(a,20,.65,np.random.default_rng(42))
    assert (indices==1).sum()==13

def test_sampling_uses_unique_layers_before_replacement():
    a=np.zeros((2,2,50),np.uint8)
    a[:,:,:21]=1
    indices=sample(a,32,.65,np.random.default_rng(42))
    assert len(set(indices))==32 and (indices<21).sum()==21
    a.fill(1)
    a[:,:,47:]=0
    indices=sample(a,32,.65,np.random.default_rng(42))
    assert len(set(indices))==24 and (indices<47).sum()==21
    old=sample(a,32,.65,np.random.default_rng(42),"with_replacement")
    assert (old<47).sum()==21 and len(set(old[old<47]))<21

