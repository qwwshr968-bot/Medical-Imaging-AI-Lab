"""Run short, real training-only and validation-only engineering checks."""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch

from src.experiment import fingerprint,read_baseline
from src.training import launch,load_model,atomic_json,process_start
from src.imaging import ROOT,arrays,catalog,grid,overlay,volume
from src.preparation import prepare,augment,splits,transform_record
from src.evaluation import inference,metrics,summary

def train(kind,**settings):
    cfg={**read_baseline(),**settings}
    if kind=="overfit":
        cfg.update(rotation_deg=0,scale_delta=0.,noise=0.,intensity_delta=0.,ap_flip=False)
    run=launch(kind,cfg,authorized_sha256=fingerprint(cfg))
    while True:
        status=json.loads((run/"status.json").read_text(encoding="utf-8"))
        if status["state"]=="complete":
            return run
        if status["state"]!="running" or process_start(status["pid"])!=status["created"]:
            raise RuntimeError(f"工程验证未完成，请查看 {run}/worker.log")
        time.sleep(1)

def main():
    smoke=train("smoke",epochs=2,slices_per_case=32)
    fit=train("overfit",epochs=180,slices_per_case=4,batch=4,lr=.001,positive_fraction=.75)
    fixed=json.loads((fit/"fixed_slices.json").read_text())
    ct,ref=catalog()[fixed["case"]]
    output=inference(ct,fit/"last_checkpoint.pt",probability=True,largest=True)
    orig,image,mask=arrays(ct,ref)
    result=volume(output/"prediction.nii.gz")
    grid(orig,result)
    pred=np.asarray(nib.as_closest_canonical(result).dataobj)
    # Select a positive training slice already used in the fit.
    index=max(fixed["indices"],key=lambda k:np.count_nonzero(mask[:,:,k]))
    net,cfg=load_model(fit/"last_checkpoint.pt")
    x,y=prepare(image,mask,[index],cfg)
    torch.manual_seed(42)
    ax,ay=augment(x,y,cfg)
    with torch.inference_mode():
        small=net(x.cuda()).argmax(1).cpu().numpy()[0]
    flipped=lambda a: np.flipud(a.T)
    native=flipped(image[:,:,index])
    truth=flipped(mask[:,:,index])
    restored=flipped(pred[:,:,index])
    fig,panels=plt.subplots(2,4,figsize=(15,8),constrained_layout=True)
    gray=lambda a: np.clip((a+150)/400,0,1)
    plots=[
        (gray(native),"Source CT / liver window"),
        (x[0,0].numpy()[::-1],"Network input"),
        (truth,"Original labels 0 / 1 / 2"),
        (y[0,0].numpy()[::-1],"Whole-liver target"),
        (overlay(ax[0,0].numpy()[::-1],[(ay[0,0].numpy()[::-1]>0,"#39c184")],.5,1),"Augmented CT + target"),
        (small[::-1],"Fit prediction / network grid"),
        (overlay(native,[(restored>0,"#ffa234")],50,400),"Restored prediction / source CT"),
        (overlay(native,[(truth>0,"#28b37c"),(restored>0,"#ee7931")],50,400,.9,True),"Reference + prediction edges")]
    for panel,(pic,title) in zip(panels.flat,plots):
        panel.imshow(pic,cmap="gray",interpolation="nearest")
        panel.set_title(title)
        panel.axis("off")
    fig.suptitle(f"Engineering check | training case {ct.name} | RAS axial slice {index} | A up, R right")
    fig.savefig(output/"sanity.png",dpi=130)
    plt.close(fig)
    finish(smoke,fit,output)

def finish(smoke,fit,output):
    fixed=json.loads((fit/"fixed_slices.json").read_text())
    ct,maskpath=catalog()[fixed["case"]]
    mask=np.asarray(nib.as_closest_canonical(volume(maskpath)).dataobj)
    index=max(fixed["indices"],key=lambda k:np.count_nonzero(mask[:,:,k]))
    val=splits()["val"][0]
    valct,valref=catalog()[val]
    original=volume(valct)
    generated=volume(smoke/"validation_prediction.nii.gz")
    grid(original,generated)
    raw_ref=np.asarray(volume(valref).dataobj)
    row=metrics(np.asarray(generated.dataobj),raw_ref>0,original.affine)
    import shutil
    shutil.copyfile(smoke/"validation_prediction.nii.gz",output/val)
    frame=pd.DataFrame([{"case":val,**row}])
    frame.to_csv(output/"cases.csv",index=False)
    summary(frame).to_csv(output/"summary.csv",index=False)
    atomic_json(output/"evaluation.json",{"checkpoint":str(smoke/"last_checkpoint.pt"),"subset":"val_first","kind":"smoke","case_count":1,"scope":"one complete validation case, last epoch"})
    atomic_json(ROOT/"work/qualified-runs.json",{"smoke":str(smoke),"overfit":str(fit),"evidence":str(output),"train_case":ct.name,"validation_case":val,"slice":index})
    print(output)

if __name__=="__main__":
    main()

