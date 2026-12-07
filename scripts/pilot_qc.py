"""Inspect best-epoch masks rescored directly on the original CT grids."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from src.imaging import PLANES, ROOT, arrays, catalog, grid, overlay, plane, volume, voxel_ml
from src.preparation import restore, splits
from src.training import atomic_json


def itk_grid(path):
    reader=sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader.GetSize(),reader.GetSpacing(),reader.GetOrigin(),reader.GetDirection()


def make_itksnap_launcher(path,ct,segmentation):
    ct=ct.relative_to(ROOT)
    segmentation=segmentation.relative_to(ROOT)
    path.write_text('@echo off\ncd /d "%~dp0..\\.."\n'
                    f'start "" "%ProgramFiles%\\ITK-SNAP 3.8\\bin\\ITK-SNAP.exe" -g "{ct}" -s "{segmentation}"\n',
                    encoding="ascii")


def reference_planes(directory,case,ct,ref,axial_index):
    x,y=np.median(np.argwhere(ref[:,:,axial_index]>0),axis=0).astype(int)
    indices=(x,y,axial_index)
    fig,panels=plt.subplots(1,3,figsize=(14,5),layout="constrained")
    for panel,view,name in zip(panels,PLANES,("Axial","Coronal","Sagittal")):
        axis,left,right,top,bottom=PLANES[view]
        index=indices[axis]
        labels=plane(ref,view,index)
        panel.imshow(overlay(plane(ct,view,index),[(labels==1,"#36da8a"),(labels==2,"#e4bb48")],
                             alpha=.75,contour=True),interpolation="nearest")
        panel.set_title(f"{name} {index} | {left}/{right} left/right, {top}/{bottom} top/bottom",fontsize=10)
        panel.axis("off")
    fig.suptitle(f"{case} | Native CT with reference contours | Liver green, tumor gold")
    fig.savefig(directory/"reference_three_planes.png",dpi=132)
    plt.close(fig)


def inspect(run):
    metadata=json.loads((run/"run_metadata.json").read_text(encoding="utf-8"))
    cases=json.loads((run/"cases.json").read_text(encoding="utf-8"))["validation"]
    if metadata["kind"]!="pilot" or cases!=splits()["val"][:3]:
        raise ValueError("质控仅支持本次 Pilot 的固定验证病例")
    history=pd.read_csv(run/"training_history.csv")
    best=int(history.loc[history.val_dice.idxmax(),"epoch"])
    metrics=pd.read_csv(run/"validation_cases.csv")
    metrics=metrics[metrics.epoch==best].set_index("case")
    directory=ROOT/"outputs/phase55"/run.name
    directory.mkdir(parents=True,exist_ok=True)
    files=catalog()
    fig,p=plt.subplots(len(cases),3,figsize=(14,12),layout="constrained")
    rows=[]
    review_case=metrics.dice.idxmin()
    for i,case in enumerate(cases):
        ct_path,reference=files[case]
        pred_path=run/"predictions"/f"epoch_{best:02d}"/case
        orig,ct,ref=arrays(ct_path,reference)
        predicted=volume(pred_path)
        grid(orig,predicted)
        if not all(np.allclose(a,b,atol=1e-5,rtol=0) for a,b in zip(itk_grid(ct_path),itk_grid(pred_path))):
            raise ValueError(f"SimpleITK 网格复核失败：{case}")
        raw=np.asarray(nib.as_closest_canonical(predicted).dataobj)
        if not np.isin(raw,[0,1]).all():
            raise ValueError(f"预测 Mask 含非二值标签：{case}")
        pred=raw>0
        truth=ref>0
        fp=pred & ~truth
        fn=truth & ~pred
        tp=truth & pred
        counts=[int(x.sum()) for x in (tp,fp,fn)]
        expected=metrics.loc[case,["tp","fp","fn"]].tolist()
        if counts!=expected:
            raise ValueError(f"导出预测的体素计数与日志不一致：{case}")
        k=int(truth.sum(axis=(0,1)).argmax())
        worst=int(fp.sum(axis=(0,1)).argmax()) if counts[1] else k
        axial=lambda array,z: plane(array,"轴位",z)
        base=axial(ct,k)
        views=[overlay(base,[(axial(ref==1,k),"#36da8a"),(axial(ref==2,k),"#e4bb48")],alpha=.66,contour=True),
               overlay(base,[(axial(truth,k),"#36da8a"),(axial(pred,k),"#f8ad5d")],alpha=.90,contour=True),
               overlay(axial(ct,worst),[(axial(tp,worst),"#36da8a"),(axial(fp,worst),"#f74545"),
                                        (axial(fn,worst),"#4b7fff")],alpha=.60)]
        titles=[f"{case.split('.')[0]} | reference, z={k}",
                f"Reference and prediction, z={k} | Dice {metrics.loc[case,'dice']:.3f}",
                f"Max false-positive area, z={worst}"]
        for axis,image,title in zip(p[i],views,titles):
            axis.imshow(image,interpolation="nearest")
            axis.set_title(title,fontsize=10)
            axis.axis("off")
        rows.append({"case":case,"epoch":best,"shape":list(orig.shape),"spacing_mm":list(itk_grid(ct_path)[1]),
                     "ref_max_axial_index":k,"fp_max_axial_index":worst,
                     **dict(zip(("tp_voxels","fp_voxels","fn_voxels"),counts)),"fp_ml":counts[1]*voxel_ml(orig)})
        if case==review_case:
            reference_planes(directory,case,ct,ref,k)
            errors=np.zeros(truth.shape,np.uint8)
            errors[tp]=1
            errors[fp]=2
            errors[fn]=3
            error_path=directory/"differences.nii.gz"
            nib.save(restore(errors,orig),error_path)
            # The launchers sit one level above this run-specific folder.
            make_itksnap_launcher(directory.parent/"ITKSNAP_Reference.bat",ct_path,reference)
            make_itksnap_launcher(directory.parent/"ITKSNAP_Prediction.bat",ct_path,pred_path)
            make_itksnap_launcher(directory.parent/"ITKSNAP_Differences.bat",ct_path,error_path)
    fig.suptitle(f"Liver pilot | best epoch {best} | RAS axial: anterior up, right on right\n"
                 "Reference green / tumor gold | Prediction orange | Differences: TP green, FP red, FN blue",fontsize=13)
    fig.savefig(directory/"masks_and_errors.png",dpi=132)
    plt.close(fig)
    atomic_json(directory/"qc.json",{"best_epoch":best,"review_case":review_case,"cases":rows})
    print(directory)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    inspect(parser.parse_args().run.resolve())
