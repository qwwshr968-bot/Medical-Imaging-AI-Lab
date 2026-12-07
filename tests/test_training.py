import numpy as np
import nibabel as nib
import pytest
import torch
from src.training import DEFAULT, model, update, predict, single_worker, save_checkpoint, load_model
from src import training
from src.experiment import check_snapshot,config_text,fingerprint

def test_training_contract(tmp_path):
    cfg={**DEFAULT,"size":32,"batch":2}
    net=model(cfg).cuda()
    x=torch.rand(2,1,32,32)
    y=(x>.5).long()
    assert net(x.cuda()).shape==(2,2,32,32)
    initial=next(net.parameters()).detach().clone()
    opt=torch.optim.AdamW(net.parameters())
    scaler=torch.amp.GradScaler("cuda")
    assert np.isfinite(update(net,opt,scaler,x,y,True))
    assert not torch.equal(initial,next(net.parameters()))
    before={k:v.clone() for k,v in net.state_dict().items()}
    image=np.ones((30,34,3),np.float32)
    pred,_,loss=predict(net,image,cfg,image)
    assert pred.shape==image.shape and np.isfinite(loss)
    assert all(torch.equal(v,before[k]) for k,v in net.state_dict().items())
    save_checkpoint(tmp_path/"ck.pt",{"model":net.state_dict(),"config":cfg})
    other,_=load_model(tmp_path/"ck.pt")
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in before.items())

def test_single_gpu(tmp_path):
    with single_worker(tmp_path):
        with pytest.raises(RuntimeError):
            with single_worker(tmp_path):
                pass


def test_config_authorization_and_disk_snapshot(tmp_path,monkeypatch):
    monkeypatch.setattr(training,"RUNS",tmp_path)
    cfg={**DEFAULT,"hu":[-100,200]}
    with pytest.raises(ValueError,match="授权配置不一致"):
        training.create_run("smoke",cfg,authorized_sha256=fingerprint(DEFAULT))
    assert not list(tmp_path.iterdir())
    approved=fingerprint(cfg)
    run=training.create_run("smoke",cfg,authorized_sha256=approved)
    path=run/"config.yaml"
    assert path.read_bytes()==config_text(cfg).encode() and check_snapshot(path,approved)==cfg
    path.write_bytes(config_text(DEFAULT).encode())
    monkeypatch.setattr(training,"catalog",lambda: pytest.fail("数据不得在配置核验前读取"))
    with pytest.raises(ValueError,match="授权配置不一致"):
        training.worker(run,approved,"smoke")
    assert '"state": "error"' in (run/"status.json").read_text(encoding="utf-8")


def test_changed_config_stops_before_next_step(tmp_path,monkeypatch):
    monkeypatch.setattr(training,"RUNS",tmp_path)
    cfg={**DEFAULT,"size":32,"batch":2,"slices_per_case":4}
    digest=fingerprint(cfg)
    run=training.create_run("smoke",cfg,authorized_sha256=digest)
    vol=np.zeros((32,32,4),np.uint8)
    vol[:,:,1:3]=1
    monkeypatch.setattr(training,"splits",lambda:{"train":["a","b"],"val":["c"]})
    monkeypatch.setattr(training,"catalog",lambda:dict.fromkeys("abc",(None,None)))
    monkeypatch.setattr(training,"arrays",lambda *_:(nib.Nifti1Image(vol,np.eye(4)),vol,vol))
    updates=[]

    def changed(*_):
        updates.append(1)
        (run/"config.yaml").write_bytes(config_text({**cfg,"lr":.01}).encode())
        return 1.

    monkeypatch.setattr(training,"update",changed)
    with pytest.raises(ValueError,match="授权配置不一致"):
        training.worker(run,digest,"smoke")
    assert len(updates)==1 and not (run/"last_checkpoint.pt").exists()

