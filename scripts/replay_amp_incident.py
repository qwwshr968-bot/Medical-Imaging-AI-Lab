"""Replay the recorded epoch prefix on CUDA, without writing to the source run."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceCELoss

from src.experiment import BASELINE_001_SHA256, check_snapshot
from src.imaging import catalog
from src.preparation import augment, prepare, sample
from src.training import RUNS, arrays, model, single_worker


def replay(source, out):
    cfg=check_snapshot(source/"config.yaml",BASELINE_001_SHA256)
    state=torch.load(source/"last_checkpoint.pt",map_location="cpu",weights_only=True)
    assert state["epoch"]==5 and cfg==state["config"]
    cases=json.loads((source/"cases.json").read_text())["train"]
    files=catalog()
    with (source/"sampling.csv").open(newline="") as f:
        logged=[r for r in csv.DictReader(f) if r["epoch"]=="6"]
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    net=model(cfg).cuda().train()
    net.load_state_dict(state["model"])
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    opt.load_state_dict(state["optimizer"])
    scaler=torch.amp.GradScaler("cuda")
    scaler.load_state_dict(state["scaler"])
    criterion=DiceCELoss(**cfg["loss_options"])
    seed=cfg["seed"]+6
    rng=np.random.default_rng(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    for j,case in enumerate(rng.permutation(cases)):
        _,ct,mask=arrays(*files[case])
        idx=sample(mask,cfg["slices_per_case"],cfg["positive_fraction"],rng,cfg["sampling"])
        if j<len(logged):
            assert case==logged[j]["case"] and idx.tolist()==json.loads(logged[j]["indices"])
        for offset in range(0,len(idx),cfg["batch"]):
            indices=idx[offset:offset+cfg["batch"]]
            x,y=augment(*prepare(ct,mask,indices,cfg),cfg)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",enabled=cfg["amp"]):
                logits=net(x.cuda())
                loss=criterion(logits.float(),y.cuda())
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            try:
                torch.nn.utils.clip_grad_norm_(net.parameters(),float("inf"),error_if_nonfinite=True)
            except RuntimeError as exc:
                bad={name:int((~torch.isfinite(p.grad)).sum()) for name,p in net.named_parameters()
                     if p.grad is not None and not torch.isfinite(p.grad).all()}
                assert j==67 and case=="liver_69.nii.gz" and bad and "non-finite" in str(exc)
                record=dict(epoch=6,case=str(case),case_number=j+1,batch=offset//cfg["batch"]+1,
                            indices=indices.tolist(),loss=loss.item(),scale=scaler.get_scale(),bad_gradients=bad,
                            steps_before=int(next(iter(opt.state.values()))["step"]))
                torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                                x=x,y=y,config=cfg),out/"fault_batch.pt")
                (out/"reproduction.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
                print(json.dumps(record),flush=True)
                return
            scaler.step(opt)
            scaler.update()
        print(f"{j+1}: {case}",flush=True)
        if j>=67:
            raise RuntimeError("Original incident did not reproduce at the expected case")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    with single_worker(RUNS):
        replay(args.source,args.out)
