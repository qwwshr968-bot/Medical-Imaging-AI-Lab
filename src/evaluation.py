from datetime import datetime
from pathlib import Path
import uuid
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import binary_erosion, label
from scipy.spatial import cKDTree
from .imaging import arrays, catalog, grid, volume, voxel_ml, ROOT
from .preparation import splits, restore, transform_record
from .training import load_model, predict, atomic_json
from .experiment import effective_config

def surface(mask,affine):
    edge=mask ^ binary_erosion(mask,border_value=0)
    return nib.affines.apply_affine(affine,np.argwhere(edge))

def surface_distances(sites,queries,spacing):
    # GetImageFromArray reverses array dimensions; spacing follows ITK x,y,z.
    image=sitk.GetImageFromArray(sites.astype(np.uint8))
    image.SetSpacing(tuple(float(s) for s in spacing[::-1]))
    field=sitk.SignedMaurerDistanceMap(image,squaredDistance=False,useImageSpacing=True)
    values=sitk.GetArrayViewFromImage(field)[queries].copy()
    values[sites[queries]]=0
    return np.abs(values)

def metrics(pred,ref,affine):
    a=np.asarray(pred,dtype=bool)
    b=np.asarray(ref,dtype=bool)
    if a.shape!=b.shape or a.ndim!=3:
        raise ValueError("评价需要同网格的三维 Mask")
    na,nb=int(a.sum()),int(b.sum())
    tp=np.count_nonzero(a & b)
    if na and nb:
        basis=affine[:3,:3]
        gram=basis.T@basis
        if np.allclose(gram,np.diag(np.diag(gram)),atol=1e-7,rtol=0):
            x=a ^ binary_erosion(a,border_value=0)
            y=b ^ binary_erosion(b,border_value=0)
            spacing=np.sqrt(np.diag(gram))
            distances=np.concatenate([surface_distances(x,y,spacing),surface_distances(y,x,spacing)])
        else:
            x,y=surface(a,affine),surface(b,affine)
            distances=np.concatenate([cKDTree(x).query(y,workers=4)[0],cKDTree(y).query(x,workers=4)[0]])
        hd=float(np.percentile(distances,95))
    else:
        hd=float("inf") if na+nb else 0.
    return {"dice":2*tp/(na+nb) if na+nb else 1.,"iou":tp/(na+nb-tp) if na+nb else 1.,
            "precision":tp/na if na else float("nan"),"recall":tp/nb if nb else float("nan"),
            "hd95_mm":hd,"empty_prediction":not na,"empty_reference":not nb}

def compare(ct,ref,manual):
    base=volume(ct)
    voxel_ml(base)
    a=volume(ref)
    b=volume(manual)
    grid(base,a)
    grid(base,b)
    pred=np.asarray(b.dataobj)
    truth=np.asarray(a.dataobj)
    if not np.isin(pred,[0,1,2]).all() or not np.isin(truth,[0,1,2]).all():
        raise ValueError("非法标签值")
    return metrics(pred>0,truth>0,base.affine)

def summary(frame):
    rng=np.random.default_rng(42)
    out=[]
    for metric in ["dice","iou","precision","recall","hd95_mm"]:
        values=frame[metric].to_numpy(float)
        finite=values[np.isfinite(values)]
        row={"metric":metric,"n":len(values),"finite":len(finite),"undefined":int(np.isnan(values).sum()),"infinite":int(np.isinf(values).sum())}
        if len(finite):
            row.update(finite_mean=finite.mean(),finite_sd=finite.std(ddof=1) if len(finite)>1 else np.nan,
                       finite_median=np.median(finite),q25=np.percentile(finite,25),q75=np.percentile(finite,75))
        if len(finite)==len(values) and len(values)>1:
            means=rng.choice(values,(2000,len(values))).mean(axis=1)
            row["ci_low"],row["ci_high"]=np.percentile(means,[2.5,97.5])
        out.append(row)
    return pd.DataFrame(out)

def new_output():
    path=ROOT/"outputs"/"analyses"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8])
    path.mkdir(parents=True)
    return path

def inference(ct_path,checkpoint,probability=False,largest=False):
    canonical=nib.as_closest_canonical(volume(ct_path))
    extent=np.array(canonical.shape[:2])*np.array(canonical.header.get_zooms()[:2])
    if extent.max()/extent.min()>1.02:
        raise ValueError("当前模型只支持近方形的物理轴位视野。此 CT 须先按物理间距保留纵横比再推理。")
    net,cfg=load_model(checkpoint)
    orig,image,_=arrays(ct_path)
    output=new_output()
    pred,prob,_=predict(net,image,cfg,probability=probability)
    nib.save(restore(pred,orig),output/"prediction.nii.gz")
    if probability:
        nib.save(restore(prob,orig),output/"probability.nii.gz")
    if largest:
        components,n=label(pred)
        if n:
            sizes=np.bincount(components.ravel())
            pred=(components==(1+sizes[1:].argmax())).astype(np.uint8)
        nib.save(restore(pred,orig),output/"largest_component.nii.gz")
    atomic_json(output/"inference.json",{"ct":str(ct_path),"checkpoint":str(checkpoint),"threshold":effective_config(cfg)["prediction_threshold"],"largest_component":largest,"transform":transform_record(orig,cfg),"config":cfg})
    return output

def evaluate(checkpoint,subset,confirmed=False):
    import json
    kind=json.loads((Path(checkpoint).parent/"run_metadata.json").read_text())["kind"]
    if subset not in {"val","val_first","test"}:
        raise ValueError("未知评价集合")
    if subset=="test" and (not confirmed or kind!="baseline"):
        raise ValueError("独立测试评价需要正式模型及确认")
    net,cfg=load_model(checkpoint)
    files=catalog()
    output=new_output()
    rows=[]
    cases=splits()["val"][:1] if subset=="val_first" else splits()[subset]
    for case in cases:
        orig,image,ref=arrays(*files[case])
        voxel_ml(orig)
        pred,_,_=predict(net,image,cfg)
        row=metrics(pred,ref>0,nib.as_closest_canonical(orig).affine)
        rows.append({"case":case,**row})
        nib.save(restore(pred,orig),output/case)
    frame=pd.DataFrame(rows).sort_values("dice")
    frame.to_csv(output/"cases.csv",index=False)
    summary(frame).to_csv(output/"summary.csv",index=False)
    atomic_json(output/"evaluation.json",{"checkpoint":str(checkpoint),"subset":subset,"kind":kind,"case_count":len(cases)})
    return output

