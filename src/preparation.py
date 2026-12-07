import csv
import hashlib
import json
import random
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from .imaging import ROOT, catalog

SPLIT = ROOT/"configs/splits.json"

def partition(names):
    names=sorted(names)
    if len(set(names))!=131 or len(names)!=131:
        raise ValueError("需要 131 个唯一病例")
    random.Random(42).shuffle(names)
    return {"train":names[:92],"val":names[92:111],"test":names[111:]}

def splits():
    saved=json.loads(SPLIT.read_text())
    if saved!=partition(catalog()):
        raise ValueError("固定划分与病例清单不一致")
    return saved

def initialize():
    value=partition(catalog())
    if SPLIT.exists():
        splits()
    else:
        with SPLIT.open("x") as out:
            json.dump(value,out,indent=2)
    csvpath=SPLIT.with_suffix(".csv")
    if not csvpath.exists():
        with csvpath.open("x",newline="") as out:
            writer=csv.writer(out)
            writer.writerow(["case_id","split"])
            writer.writerows((case,group) for group,names in value.items() for case in names)

def split_version():
    return hashlib.sha256(SPLIT.read_bytes()).hexdigest()

def stack(array, indices):
    return torch.from_numpy(np.ascontiguousarray(array[:,:,indices].transpose(2,1,0)))[:,None]

def prepare(image,mask,indices,cfg):
    size=(cfg["size"],)*2
    low,high=cfg["hu"]
    x=stack(image,indices).float().clamp(low,high).sub(low).div(high-low)
    x=F.interpolate(x,size,mode="bilinear",align_corners=False)
    y=None if mask is None else F.interpolate((stack(mask,indices)>0).float(),size,mode="nearest-exact").long()
    return x,y

def augment(x,y,cfg):
    n=len(x)
    angle=(torch.rand(n)*2-1)*np.deg2rad(cfg["rotation_deg"])
    scale=1+(torch.rand(n)*2-1)*cfg["scale_delta"]
    c,s=angle.cos()*scale,angle.sin()*scale
    theta=torch.zeros(n,2,3)
    theta[:,0,0]=theta[:,1,1]=c
    theta[:,0,1]=-s
    theta[:,1,0]=s
    if cfg.get("ap_flip",False):
        theta[:,1]*=torch.where(torch.rand(n,1)<.5,-1.,1.)
    coords=F.affine_grid(theta,x.shape,align_corners=False)
    x=F.grid_sample(x,coords,mode="bilinear",padding_mode="border",align_corners=False)
    y=F.grid_sample(y.float(),coords,mode="nearest",padding_mode="border",align_corners=False).long()
    x=x+(torch.rand(n,1,1,1)*2-1)*cfg["intensity_delta"]+torch.randn_like(x)*cfg["noise"]
    return x.clamp(0,1),y

def sample(mask,n,positive_fraction,rng,policy="unique_then_replacement"):
    occupied=mask.any(axis=(0,1))
    pos=np.flatnonzero(occupied)
    neg=np.flatnonzero(~occupied)
    count=round(n*positive_fraction) if len(neg) else n
    if not len(pos):
        count=0
    def draw(pool, amount):
        if policy=="with_replacement":
            return rng.choice(pool,amount,replace=True)
        kept=rng.choice(pool,min(amount,len(pool)),replace=False)
        return np.concatenate([kept,rng.choice(pool,max(0,amount-len(pool)),replace=True)])
    choices=np.concatenate([draw(pos,count),draw(neg,n-count)])
    rng.shuffle(choices)
    return choices

def transform_record(orig,cfg):
    canonical=nib.as_closest_canonical(orig)
    return {"original_shape":orig.shape,"original_affine":orig.affine.tolist(),
            "ras_shape":canonical.shape,"ras_affine":canonical.affine.tolist(),"input_yx":[cfg["size"]]*2,
            "hu":cfg["hu"],"crop":None,"through_plane_resampling":False,
            "ct_resize":"bilinear, align_corners=False","mask_resize":"nearest-exact",
            "layout":"RAS xyz -> axial z,1,y,x"}

def restore(ras,orig):
    reverse=nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(("R","A","S")),nib.orientations.io_orientation(orig.affine))
    native=nib.orientations.apply_orientation(ras,reverse)
    header=orig.header.copy()
    header.set_data_dtype(native.dtype)
    result=nib.Nifti1Image(native,orig.affine,header)
    for method in ("qform","sform"):
        matrix,code=getattr(orig,"get_"+method)(coded=True)
        getattr(result,"set_"+method)(matrix,int(code))
    result.header.set_slope_inter(1,0)
    return result

if __name__=="__main__":
    initialize()

