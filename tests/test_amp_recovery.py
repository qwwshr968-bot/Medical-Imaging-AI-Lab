import copy

import pytest
import torch

from src.training import AmpSafety, check_finite_state, update


def inputs():
    net=torch.nn.Conv2d(1,2,1).cuda()
    opt=torch.optim.AdamW(net.parameters())
    x=torch.ones(2,1,4,4)
    return net,opt,torch.amp.GradScaler("cuda",init_scale=32),x,x.long(),AmpSafety()


def test_overflow_skips_and_backs_off_then_recovers():
    net,opt,scaler,x,y,guard=inputs()
    update(net,opt,scaler,x,y,True,guard=guard)
    before=copy.deepcopy(net.state_dict())
    moments=copy.deepcopy(opt.state_dict()["state"])
    hook=net.weight.register_hook(lambda g:torch.full_like(g,float("inf")))
    update(net,opt,scaler,x,y,True,guard=guard)
    hook.remove()
    assert guard.consecutive==1 and scaler.get_scale()==16
    assert all(torch.equal(p,before[k]) for k,p in net.state_dict().items())
    assert all(torch.equal(v,moments[k][name]) for k,st in opt.state_dict()["state"].items() for name,v in st.items())
    update(net,opt,scaler,x,y,True,guard=guard)
    assert guard.consecutive==0 and guard.total_skips==1
    assert not torch.equal(net.weight,before["weight"])


def test_persistent_overflow_stops_without_update():
    net,opt,scaler,x,y,guard=inputs()
    net.weight.register_hook(lambda g:torch.full_like(g,float("nan")))
    before=net.weight.detach().clone()
    for _ in range(2):
        update(net,opt,scaler,x,y,True,guard=guard)
    with pytest.raises(FloatingPointError,match="连续 3"):
        update(net,opt,scaler,x,y,True,guard=guard)
    assert not opt.state and torch.equal(net.weight,before) and guard.total_skips==3


def test_nonfinite_loss_and_contaminated_state_stop():
    net,opt,scaler,x,y,guard=inputs()
    with pytest.raises(ValueError,match="Loss NaN"):
        update(net,opt,scaler,x*float("nan"),y,True,guard=guard)
    assert not opt.state and scaler.get_scale()==32
    update(net,opt,scaler,x,y,True,guard=guard)
    opt.state[net.weight]["exp_avg_sq"].fill_(float("inf"))
    with pytest.raises(FloatingPointError,match="优化器状态"):
        check_finite_state(net,opt)
    with torch.no_grad():
        net.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError,match="模型参数"):
        check_finite_state(net,opt)
