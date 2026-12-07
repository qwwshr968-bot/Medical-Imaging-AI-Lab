"""Local training worker. JSON documents are also valid YAML 1.2 configs."""
import argparse
from contextlib import contextmanager
import csv
import ctypes
import hashlib
from ctypes import wintypes
from datetime import datetime
import json
import msvcrt
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import dataclass

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from .imaging import ROOT,RUNS,arrays,catalog
from .preparation import splits,split_version,prepare,augment,sample,restore,transform_record
from .experiment import (BASELINE_001_SHA256, BASELINE_001_SPLIT, check_snapshot, config_text,
                         effective_config, fingerprint, read_baseline, read_baseline_001, validate_config)

DEFAULT=read_baseline()
LOSS=DiceCELoss(**DEFAULT["loss_options"])
CASE_COUNTS={"smoke": (2,1), "overfit": (1,0), "pilot": (10,3), "baseline": (92,19)}

def atomic_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if attempt==4:
                raise
            time.sleep(.05)

@contextmanager
def single_worker(lockdir, name="worker.lock"):
    lockdir.mkdir(parents=True,exist_ok=True)
    with (lockdir/name).open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as error:
            raise RuntimeError("已有训练进程占用 GPU") from error
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)

def model(cfg):
    cfg=effective_config(cfg)
    return UNet(cfg["spatial_dims"],cfg["in_channels"],cfg["out_channels"],tuple(cfg["channels"]),
                tuple(cfg["strides"]),num_res_units=cfg["num_res_units"],norm=cfg["norm"],act=cfg["activation"])

def save_checkpoint(path,state):
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)

def archive_checkpoint(source,target):
    tmp=target.with_suffix(".tmp")
    shutil.copy2(source,tmp)
    os.replace(tmp,target)

def load_model(path):
    state=torch.load(path,map_location="cpu",weights_only=True)
    net=model(state["config"])
    net.load_state_dict(state["model"])
    return net.to("cuda").eval(),state["config"]

@dataclass
class AmpSafety:
    total_skips: int = 0
    consecutive: int = 0


def check_finite_state(net,opt):
    for label,tensors in (("模型参数",net.parameters()),
                          ("模型缓冲区",net.buffers()),
                          ("优化器状态",(v for group in opt.state.values() for v in group.values()
                                        if torch.is_tensor(v)))):
        # AdamW step counters can reside on CPU while moments are on CUDA.
        by_device={}
        for t in tensors:
            if t.is_floating_point():
                by_device.setdefault(t.device,[]).append(torch.isfinite(t.detach()).all())
        if any(not torch.stack(checks).all().item() for checks in by_device.values()):
            raise FloatingPointError(f"{label}含 NaN / Inf，停止训练")


def update(net,opt,scaler,x,y,amp,criterion=LOSS,guard=None):
    net.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",enabled=amp):
        logits=net(x.cuda())
        loss=criterion(logits.float(),y.cuda())
    if not torch.isfinite(loss):
        raise ValueError("Loss NaN / Inf")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    if guard is None or not scaler.is_enabled():
        torch.nn.utils.clip_grad_norm_(net.parameters(),float("inf"),error_if_nonfinite=True)
    old_scale=scaler.get_scale() if guard is not None else None
    scaler.step(opt)
    scaler.update()
    if guard is not None:
        new_scale=scaler.get_scale()
        if not np.isfinite(new_scale) or new_scale<=0:
            raise FloatingPointError("AMP 缩放倍数无效")
        skipped=new_scale<old_scale
        guard.total_skips+=int(skipped)
        guard.consecutive=guard.consecutive+1 if skipped else 0
        check_finite_state(net,opt)
        if guard.consecutive>=3:
            raise FloatingPointError("连续 3 个训练批次梯度溢出，停止训练")
    return loss.item()

@torch.inference_mode()
def predict(net,image,cfg,reference=None,probability=False,check_config=None):
    net.eval()
    output=np.empty(image.shape,np.uint8)
    prob=np.empty(image.shape,np.float32) if probability else None
    total=0.
    cfg=effective_config(cfg)
    criterion=DiceCELoss(**cfg["loss_options"]) if reference is not None else None
    for start in range(0,image.shape[2],cfg["batch"]):
        if check_config is not None:
            check_config()
        end=min(start+cfg["batch"],image.shape[2])
        x,y=prepare(image,reference,np.arange(start,end),cfg)
        with torch.autocast("cuda",enabled=cfg["amp"]):
            logits=net(x.cuda()).float()
        if not torch.isfinite(logits).all():
            raise ValueError("推理输出 NaN / Inf")
        if y is not None:
            batch_loss=criterion(logits,y.cuda()).item()
            if not np.isfinite(batch_loss):
                raise ValueError("验证 Loss NaN / Inf")
            total+=batch_loss*(end-start)
        scores=logits.softmax(1)[:,1:2]
        native=F.interpolate(scores,size=(image.shape[1],image.shape[0]),mode="bilinear",align_corners=False)[:,0].cpu().numpy().transpose(2,1,0)
        output[:,:,start:end]=native>=cfg["prediction_threshold"]
        if prob is not None:
            prob[:,:,start:end]=native
    return output,prob,total/image.shape[2]

def dice(a,b):
    total=int(a.sum())+int(b.sum())
    return 2*np.count_nonzero(a & b)/total if total else 1.

def create_run(kind,cfg,resume=None,*,authorized_sha256,experiment=None):
    if kind not in CASE_COUNTS:
        raise ValueError("未知实验类型")
    if fingerprint(cfg)!=authorized_sha256 or cfg!=effective_config(cfg):
        raise ValueError("实际配置与授权配置不一致")
    validate_config(cfg)
    if kind=="pilot" and resume is None and cfg!={**read_baseline(),"epochs":3}:
        raise ValueError("Pilot 必须使用 Baseline 默认参数及 3 个 Epoch")
    if experiment is not None:
        if experiment!="Baseline 001" or kind!="baseline" or cfg!=read_baseline_001() or authorized_sha256!=BASELINE_001_SHA256:
            raise ValueError("Baseline 001 必须严格使用已授权的冻结配置")
        if split_version()!=BASELINE_001_SPLIT:
            raise ValueError("Baseline 001 的固定病例划分摘要不匹配")
        if resume is None:
            for existing in RUNS.glob("*/run_metadata.json"):
                if json.loads(existing.read_text(encoding="utf-8")).get("experiment")==experiment:
                    raise ValueError("Baseline 001 已有运行目录，请查看现有任务或恢复该任务")
    git=shutil.which("git") or Path(sys.base_prefix).parent/"native/git/cmd/git.exe"
    if not Path(git).is_file():
        raise FileNotFoundError("找不到 Git，请将 Git 加入 PATH 以记录实验提交")
    run=RUNS/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+kind+"-"+uuid.uuid4().hex[:6])
    run.mkdir(parents=True)
    (run/"config.yaml").write_bytes(config_text(cfg).encode("utf-8"))
    metadata={"id":run.name,"kind":kind,"split_sha256":split_version(),"git":subprocess.check_output([git,"rev-parse","HEAD"],cwd=ROOT,text=True).strip(),"resume":str(resume) if resume else None,"model":cfg["model"],"optimizer":cfg["optimizer"],"loss":cfg["loss"],"device":torch.cuda.get_device_name(0),"authorized_config_sha256":authorized_sha256}
    if experiment:
        metadata["experiment"]=experiment
        if resume:
            previous=json.loads((Path(resume).parent/"run_metadata.json").read_text(encoding="utf-8"))
            metadata.update(original_run_id=previous.get("original_run_id",previous["id"]),
                            parent_run_id=previous["id"],parent_git=previous["git"],
                            resume_sha256=hashlib.sha256(Path(resume).read_bytes()).hexdigest(),
                            amp_policy="GradScaler skip/backoff; stop after 3 consecutive overflows")
            diff=subprocess.check_output([git,"diff",previous["git"],metadata["git"],"--","src","scripts","tests"],cwd=ROOT)
            (run/"code_revision.patch").write_bytes(diff)
    sources=[ROOT/"app.py",ROOT/"configs/baseline.yaml",*sorted((ROOT/"src").glob("*.py"))]
    if kind=="pilot":
        sources.append(ROOT/"scripts/pilot.py")
    if experiment:
        sources.append(ROOT/"scripts/baseline001.py")
    metadata["source_sha256"]={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sources if p.is_file()}
    atomic_json(run/"run_metadata.json",metadata)
    shutil.copyfile(ROOT/"outputs/requirements-lock.txt",run/"requirements-lock.txt")
    return run

def launch(kind,cfg,resume=None,*,authorized_sha256,experiment=None):
    # Reject a live worker before allocating another experiment directory.
    with single_worker(RUNS,"launch.lock"):
        with single_worker(RUNS):
            run=create_run(kind,cfg,resume,authorized_sha256=authorized_sha256,experiment=experiment)
        flags=subprocess.CREATE_NO_WINDOW
        if experiment=="Baseline 001":
            flags|=subprocess.CREATE_BREAKAWAY_FROM_JOB|subprocess.CREATE_NEW_PROCESS_GROUP
        with (run/"worker.log").open("w",encoding="utf-8") as log:
            child=subprocess.Popen([sys.executable,"-u","-m","src.training",str(run),authorized_sha256,kind],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
        while not (run/"status.json").exists():
            if child.poll() is not None:
                raise RuntimeError(f"训练进程启动失败，请查看 {run}/worker.log")
            time.sleep(.1)
        if json.loads((run/"status.json").read_text(encoding="utf-8"))["state"]=="error":
            raise RuntimeError(f"训练进程启动失败，请查看 {run}/worker.log")
    return run

def append_row(path,row):
    with path.open("a",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=row)
        if out.tell()==0:
            writer.writeheader()
        writer.writerow(row)


HISTORY_FIELDS=("epoch","train_loss","val_loss","val_dice","learning_rate","train_seconds",
                "slices_per_second","seconds","peak_gpu_mib","train_slices","train_unique_slices",
                "train_load_seconds","train_input_seconds","val_seconds","val_load_seconds","val_slices",
                "val_precision","val_recall","optimizer_updates","amp_skipped_batches")


def run_training(run,authorized_sha256,expected_kind):
    def check_config():
        return check_snapshot(run/"config.yaml",authorized_sha256)

    cfg=check_config()
    meta=json.loads((run/"run_metadata.json").read_text(encoding="utf-8"))
    kind=meta["kind"]
    formal=meta.get("experiment")=="Baseline 001"
    if kind!=expected_kind or meta["authorized_config_sha256"]!=authorized_sha256:
        raise ValueError("实验类型或授权摘要不匹配")
    if meta["split_sha256"]!=split_version():
        raise ValueError("病例划分与启动时的版本不同")
    if formal and (authorized_sha256!=BASELINE_001_SHA256 or split_version()!=BASELINE_001_SPLIT):
        raise ValueError("Baseline 001 配置或划分摘要不匹配")
    validate_config(cfg)
    groups=splits()
    files=catalog()
    n_train,n_val=CASE_COUNTS[kind]
    trains=groups["train"][:n_train]
    vals=groups["val"][:n_val]
    if len(trains)!=n_train or len(vals)!=n_val or set(trains)&set(vals):
        raise ValueError("实验病例数量不符，或训练与验证病例重叠")
    atomic_json(run/"cases.json",{"train":trains,"validation":vals})
    transforms=run/"transforms"
    transforms.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    net=model(cfg).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    criterion=DiceCELoss(**cfg["loss_options"])
    scaler=torch.amp.GradScaler("cuda",enabled=cfg["amp"])
    guard=AmpSafety() if formal else None
    best=-float("inf")
    stale=0
    start=0
    if meta["resume"]:
        source=Path(meta["resume"])
        previous=json.loads((source.parent/"run_metadata.json").read_text(encoding="utf-8"))
        state=torch.load(source,map_location="cpu",weights_only=True)
        if (previous["split_sha256"]!=split_version() or previous["kind"]!=kind or
                meta.get("experiment")!=previous.get("experiment") or cfg!=effective_config(state["config"])):
            raise ValueError("Checkpoint 与实验配置不匹配")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        best,stale,start=state["best"],state["stale"],state["epoch"]
        if formal:
            check_finite_state(net,opt)
            guard=AmpSafety(**state.get("amp_safety",{}))
            atomic_json(run/"resume_state.json",{"source":source.parent.name,"checkpoint_epoch":start,
                        "first_epoch":start+1,"best_dice":best,"best_epoch":state["best_epoch"],
                        "stale":stale,"scaler":scaler.state_dict(),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest()})
            audit=run/"prior_run"
            audit.mkdir()
            for name in ("worker.log","status.json","progress.json","hardware.csv","sampling.csv","run_metadata.json","amp_batches.csv"):
                if (source.parent/name).is_file():
                    shutil.copy2(source.parent/name,audit/name)
            archive=run/"checkpoints"
            if (source.parent/"checkpoints").is_dir():
                shutil.copytree(source.parent/"checkpoints",archive)
            archive.mkdir(exist_ok=True)
            archive_checkpoint(source,archive/f"epoch_{start:03d}.pt")
            old_best=source.parent/"best_checkpoint.pt"
            if old_best.exists() and state.get("best_epoch") and not (archive/f"epoch_{state['best_epoch']:03d}.pt").exists():
                best_state=torch.load(old_best,map_location="cpu",weights_only=True)
                if best_state.get("epoch")==state["best_epoch"] and "optimizer" in best_state:
                    archive_checkpoint(old_best,archive/f"epoch_{state['best_epoch']:03d}.pt")
            archive_checkpoint(source,run/"last_checkpoint.pt")
        if state.get("best_model") is not None:
            save_checkpoint(run/"best_checkpoint.pt",{"model":state["best_model"],"config":cfg,
                            "epoch":state["best_epoch"],"best":best})
        else:
            shutil.copyfile(source.parent/"best_checkpoint.pt",run/"best_checkpoint.pt")
        with (source.parent/"training_history.csv").open(newline="") as inp, (run/"training_history.csv").open("w",newline="") as out:
            reader=csv.DictReader(inp)
            fields=HISTORY_FIELDS+("fit_dice",) if kind=="overfit" else HISTORY_FIELDS
            writer=csv.DictWriter(out,fieldnames=fields,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(row for row in reader if int(row["epoch"])<=start)
        if formal:
            for name in ("validation_cases.csv","sampling.csv"):
                with (source.parent/name).open(newline="",encoding="utf-8") as inp:
                    for row in csv.DictReader(inp):
                        if int(row["epoch"])<=start:
                            append_row(run/name,row)
            for epoch in range(1,start+1):
                rel=Path("predictions")/f"epoch_{epoch:02d}"
                shutil.copytree(source.parent/rel,run/rel)
    torch.cuda.reset_peak_memory_stats()
    fixed=None
    if start and (run/"best_checkpoint.pt").exists():
        saved_best=torch.load(run/"best_checkpoint.pt",map_location="cpu",weights_only=True)
        best_weights=saved_best["model"]
        best_epoch=saved_best["epoch"]
    else:
        best_weights=None
        best_epoch=0
    epoch_times=[]
    def progress(stage,index):
        if formal:
            fraction=(.66*index/len(trains) if stage=="train" else
                      .66+.34*index/len(vals))
            predicted=float(np.mean(epoch_times[-5:])) if epoch_times else 436.
            eta=max(0.,(cfg["epochs"]-epoch+1-fraction)*predicted)
            atomic_json(run/"progress.json",{"epoch":epoch,"max_epochs":cfg["epochs"],"phase":stage,
                        "cases_done":index,"cases_total":len(trains) if stage=="train" else len(vals),
                        "eta_seconds":eta,"eta_from_completed_epochs":bool(epoch_times),"best_epoch":best_epoch,
                        "epochs_without_improvement":stale})
    if start and vals and stale>=cfg["patience"]:
        return
    for epoch in range(start+1,cfg["epochs"]+1):
        if (run/"STOP").exists():
            break
        if formal and split_version()!=BASELINE_001_SPLIT:
            raise ValueError("训练中固定病例划分摘要发生变化")
        begin=time.perf_counter()
        rng=np.random.default_rng(cfg["seed"]+epoch)
        random.seed(cfg["seed"]+epoch)
        torch.manual_seed(cfg["seed"]+epoch)
        weighted_loss=0.
        count=0
        batches=0
        skips_before=guard.total_skips if guard else 0
        unique_count=0
        train_load=0.
        input_time=0.
        progress("train",0)
        for case_number,case in enumerate(rng.permutation(trains),1):
            load_s=0.
            if fixed is None:
                loading=time.perf_counter()
                original,ct,mask=arrays(*files[case])
                load_s=time.perf_counter()-loading
                train_load+=load_s
                record=transforms/(case+".json")
                if not record.exists():
                    atomic_json(record,transform_record(original,cfg))
                sampler=np.random.default_rng(cfg["seed"]+1) if kind=="overfit" else rng
                idx=sample(mask,cfg["slices_per_case"],cfg["positive_fraction"],sampler,cfg["sampling"])
                if kind=="overfit":
                    fixed=prepare(ct,mask,idx,cfg)
                    atomic_json(run/"fixed_slices.json",{"case":str(case),"indices":idx.tolist()})
            positives=int(np.count_nonzero(mask.any(axis=(0,1))[idx]))
            unique=int(np.unique(idx).size)
            unique_count+=unique
            for i in range(0,len(idx),cfg["batch"]):
                preparing=time.perf_counter()
                if fixed is None:
                    x,y=prepare(ct,mask,idx[i:i+cfg["batch"]],cfg)
                    x,y=augment(x,y,cfg)
                else:
                    x,y=(v[i:i+cfg["batch"]] for v in fixed)
                input_time+=time.perf_counter()-preparing
                check_config()
                if guard is None:
                    batch_loss=update(net,opt,scaler,x,y,cfg["amp"],criterion)
                else:
                    before=scaler.get_scale()
                    batch_loss=None
                    error=""
                    try:
                        batch_loss=update(net,opt,scaler,x,y,cfg["amp"],criterion,guard)
                    except Exception as exc:
                        error=str(exc)
                        raise
                    finally:
                        append_row(run/"amp_batches.csv",{"epoch":epoch,"case":case,"batch":i//cfg["batch"]+1,
                                   "indices":json.dumps(idx[i:i+cfg["batch"]].tolist()),"loss":batch_loss,
                                   "scale_before":before,"scale_after":scaler.get_scale(),
                                   "consecutive_skips":guard.consecutive,"total_skips":guard.total_skips,"error":error})
                batches+=1
                weighted_loss+=batch_loss*len(x)
                count+=len(x)
            append_row(run/"sampling.csv",{"epoch":epoch,"case":str(case),"slices":len(idx),
                       "positive_slices":positives,"negative_slices":len(idx)-positives,"unique_slices":unique,
                       "decode_seconds":load_s,"volume_voxels":ct.size,"indices":json.dumps(idx.tolist())})
            progress("train",case_number)
            if (run/"STOP").exists():
                return
        train_s=time.perf_counter()-begin
        scores=[]
        val_losses=[]
        precisions=[]
        recalls=[]
        val_load=0.
        val_slices=0
        validating=time.perf_counter()
        progress("validation",0)
        for case_number,case in enumerate(vals,1):
            if (run/"STOP").exists():
                return
            case_begin=time.perf_counter()
            orig,image,ref=arrays(*files[case])
            load_s=time.perf_counter()-case_begin
            val_load+=load_s
            val_slices+=image.shape[2]
            record=transforms/(case+".json")
            if not record.exists():
                atomic_json(record,transform_record(orig,cfg))
            predict_start=time.perf_counter()
            pred,_,loss=predict(net,image,cfg,ref,check_config=check_config)
            infer_s=time.perf_counter()-predict_start
            n_pred=int(np.count_nonzero(pred))
            n_ref=int(np.count_nonzero(ref))
            tp=int(np.count_nonzero(pred & (ref>0)))
            case_dice=2*tp/(n_pred+n_ref) if n_pred+n_ref else 1.
            scores.append(case_dice)
            val_losses.append(loss)
            if n_pred:
                precisions.append(tp/n_pred)
            if n_ref:
                recalls.append(tp/n_ref)
            append_row(run/"validation_cases.csv",{"epoch":epoch,"case":case,"slices":image.shape[2],
                       "loss":loss,"dice":case_dice,"precision":tp/n_pred if n_pred else "",
                       "recall":tp/n_ref if n_ref else "","tp":tp,"fp":n_pred-tp,"fn":n_ref-tp,
                       "decode_seconds":load_s,"prediction_seconds":infer_s,"volume_voxels":image.size})
            if kind=="smoke":
                nib.save(restore(pred,orig),run/"validation_prediction.nii.gz")
                atomic_json(run/"transform.json",transform_record(orig,cfg))
            if kind=="pilot" or formal and case in vals[:3]:
                masks=run/"predictions"/f"epoch_{epoch:02d}"
                masks.mkdir(parents=True,exist_ok=True)
                nib.save(restore(pred,orig),masks/case)
            progress("validation",case_number)
        train_loss=weighted_loss/count
        score=float(np.mean(scores)) if scores else -train_loss
        row={"epoch":epoch,"train_loss":train_loss,"val_loss":np.mean(val_losses) if vals else "",
             "val_dice":score if vals else "","learning_rate":opt.param_groups[0]["lr"],"train_seconds":train_s,
             "slices_per_second":count/train_s,"seconds":time.perf_counter()-begin,"peak_gpu_mib":torch.cuda.max_memory_allocated()/2**20,
             "train_slices":count,"train_unique_slices":unique_count,"train_load_seconds":train_load,
             "train_input_seconds":input_time,"val_seconds":time.perf_counter()-validating,
             "val_load_seconds":val_load,"val_slices":val_slices,
             "val_precision":float(np.mean(precisions)) if precisions else "",
             "val_recall":float(np.mean(recalls)) if recalls else ""}
        skipped=guard.total_skips-skips_before if guard else 0
        row["optimizer_updates"]=batches-skipped
        row["amp_skipped_batches"]=skipped
        if fixed is not None:
            with torch.inference_mode():
                net.eval()
                small=net(fixed[0].cuda()).argmax(1).cpu().numpy()
                row["fit_dice"]=dice(small,fixed[1][:,0].numpy()>0)
        check_config()
        append_row(run/"training_history.csv",row)
        print(json.dumps(row),flush=True)
        improved=score>best
        best=max(best,score)
        stale=0 if improved else stale+1
        state={"config":cfg,"epoch":epoch,"model":net.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"best":best,"stale":stale}
        if formal:
            state["amp_safety"]=vars(guard).copy()
        if improved:
            save_checkpoint(run/"best_checkpoint.pt",state)
            best_weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            best_epoch=epoch
        save_checkpoint(run/"last_checkpoint.pt",{**state,"best_model":best_weights,"best_epoch":best_epoch})
        if formal:
            archive=run/"checkpoints"
            archive.mkdir(exist_ok=True)
            archive_checkpoint(run/"last_checkpoint.pt",archive/f"epoch_{epoch:03d}.pt")
        epoch_times.append(time.perf_counter()-begin)
        if vals and stale>=cfg["patience"]:
            break

def worker(run,authorized_sha256,expected_kind):
    try:
        with single_worker(RUNS):
            check_snapshot(run/"config.yaml",authorized_sha256)
            meta=json.loads((run/"run_metadata.json").read_text(encoding="utf-8"))
            formal=meta.get("experiment")=="Baseline 001"
            identity={"pid":os.getpid(),"created":process_start(os.getpid())}
            atomic_json(run/"status.json",{"state":"running",**identity})
            if formal:
                from .baseline import telemetry
                with telemetry(run,current_ram):
                    run_training(run,authorized_sha256,expected_kind)
            else:
                run_training(run,authorized_sha256,expected_kind)
            check_snapshot(run/"config.yaml",authorized_sha256)
            resources={"peak_working_set_mib":peak_ram(),"peak_gpu_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                       "peak_gpu_reserved_mib":torch.cuda.max_memory_reserved()/2**20}
            stopped=(run/"STOP").exists()
            if formal and not stopped:
                from .baseline import report
                atomic_json(run/"status.json",{"state":"finalizing",**identity,**resources})
                report(run,resources)
            atomic_json(run/"status.json",{"state":"stopped" if stopped else "complete",**resources})
    except Exception:
        atomic_json(run/"status.json",{"state":"error","detail":traceback.format_exc()})
        raise

def process_start(pid):
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=wintypes.HANDLE
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:
        return None
    times=[wintypes.FILETIME() for _ in range(4)]
    try:
        if not kernel.GetProcessTimes(wintypes.HANDLE(handle),*(ctypes.byref(t) for t in times)):
            return None
        return times[0].dwHighDateTime<<32 | times[0].dwLowDateTime
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))

def process_memory():
    class MemoryCounters(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD),("peak",ctypes.c_size_t),
                  ("current",ctypes.c_size_t),("rest",ctypes.c_size_t*6)]
    counters=MemoryCounters()
    counters.cb=ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(counters),counters.cb):
        raise ctypes.WinError()
    return counters

def peak_ram():
    return process_memory().peak/2**20

def current_ram():
    return process_memory().current/2**20

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("authorized_sha256")
    parser.add_argument("kind",choices=CASE_COUNTS)
    args=parser.parse_args()
    worker(args.run,args.authorized_sha256,args.kind)

