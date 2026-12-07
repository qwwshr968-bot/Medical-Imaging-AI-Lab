"""Validate the guarded optimizer step on the isolated, reproduced failure."""
import argparse
import copy
import json
from pathlib import Path

import torch
from monai.losses import DiceCELoss

from src.training import AmpSafety, RUNS, model, single_worker, update


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return torch.equal(a,b) if torch.is_tensor(a) else a==b


def first_bad_operations(net,criterion,x,y,scale):
    """Observe autograd edges where finite incoming gradients turn non-finite."""
    net.zero_grad(set_to_none=True)
    with torch.autocast("cuda"):
        loss=criterion(net(x.cuda()).float(),y.cuda())
    root=loss*scale
    nodes=[root.grad_fn]
    seen=set()
    handles=[]
    transitions=[]
    while nodes:
        node=nodes.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        nodes.extend(parent for parent,_ in node.next_functions)

        def observe(inputs,outputs,name=node.name()):
            incoming=[t for t in outputs if t is not None]
            outgoing=[t for t in inputs if t is not None]
            if incoming and all(torch.isfinite(t).all() for t in incoming):
                bad=[t for t in outgoing if not torch.isfinite(t).all()]
                if bad:
                    transitions.append(dict(operator=name,incoming_max_abs=max(t.abs().max().item() for t in incoming),
                                            incoming_dtypes=[str(t.dtype) for t in incoming],
                                            bad_dtypes=[str(t.dtype) for t in bad],
                                            nan=sum(torch.isnan(t).sum().item() for t in bad),
                                            inf=sum(torch.isinf(t).sum().item() for t in bad)))
        handles.append(node.register_hook(observe))
    try:
        root.backward()
    finally:
        for handle in handles:
            handle.remove()
    assert transitions, "Unable to localize the nonfinite gradient transition"
    return transitions


def verify(directory):
    data=torch.load(directory/"fault_batch.pt",map_location="cpu",weights_only=True)
    cfg=data["config"]
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    net=model(cfg).cuda().train()
    net.load_state_dict(data["model"])
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    opt.load_state_dict(data["optimizer"])
    criterion=DiceCELoss(**cfg["loss_options"])
    scaler=torch.amp.GradScaler("cuda")
    scaler.load_state_dict(data["scaler"])
    guard=AmpSafety()
    x,y=data["x"],data["y"]
    params=copy.deepcopy(net.state_dict())
    optimizer=copy.deepcopy(opt.state_dict())
    before=scaler.get_scale()
    transitions=first_bad_operations(net,criterion,x,y,before)
    first=update(net,opt,scaler,x,y,True,criterion,guard)
    after=scaler.get_scale()
    assert guard.consecutive==guard.total_skips==1 and after==before*data["scaler"]["backoff_factor"]
    assert equal(params,net.state_dict()) and equal(optimizer,opt.state_dict())
    # Independent FP32 backward on the identical weights and input, no optimizer step.
    opt.zero_grad(set_to_none=True)
    fp32=criterion(net(x.cuda()),y.cuda())
    fp32.backward()
    assert torch.isfinite(fp32) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    retry_scale=after
    second=update(net,opt,scaler,x,y,True,criterion,guard)
    if guard.consecutive:
        assert equal(params,net.state_dict()) and equal(optimizer,opt.state_dict())
        retry_scale=scaler.get_scale()
        second=update(net,opt,scaler,x,y,True,criterion,guard)
    assert guard.consecutive==0
    assert not equal(params,net.state_dict()) and not equal(optimizer,opt.state_dict())
    assert all(v["step"].item()==optimizer["state"][i]["step"].item()+1 for i,v in opt.state_dict()["state"].items())
    result=dict(original_scale=before,reduced_scale=after,successful_scale=retry_scale,
                transitions=transitions,total_skips=guard.total_skips,first_loss=first,lower_scale_loss=second,
                fp32_loss=fp32.item(),fp32_gradients_finite=True,overflow_skipped=True,
                skipped_model_and_optimizer_bitwise_unchanged=True,lower_scale_update_verified=True,
                device=torch.cuda.get_device_name())
    (directory/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    with single_worker(RUNS):
        verify(args.directory)
