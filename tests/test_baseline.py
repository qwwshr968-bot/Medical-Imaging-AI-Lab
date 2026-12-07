import json

import pandas as pd
import pytest

from src import baseline, training
from src.experiment import BASELINE_001_SHA256, fingerprint, read_baseline_001


def test_baseline001_rejects_a_different_approved_configuration(tmp_path,monkeypatch):
    monkeypatch.setattr(training,"RUNS",tmp_path)
    cfg=read_baseline_001()
    assert fingerprint(cfg)==BASELINE_001_SHA256
    changed={**cfg,"epochs":3}
    with pytest.raises(ValueError,match="冻结配置"):
        training.create_run("baseline",changed,authorized_sha256=fingerprint(changed),experiment="Baseline 001")
    assert not list(tmp_path.iterdir())


def test_baseline_report_uses_best_complete_epoch(tmp_path,monkeypatch):
    validation=[f"case_{i}.nii.gz" for i in range(19)]
    for name,value in [("config.yaml",read_baseline_001()),("cases.json",{"validation":validation}),
                       ("run_metadata.json",{"git":"fixture","authorized_config_sha256":BASELINE_001_SHA256,
                                             "split_sha256":"fixture"})]:
        (tmp_path/name).write_text(json.dumps(value),encoding="utf-8")
    history=[]
    cases=[]
    for epoch,dice in [(1,.75),(2,.50)]:
        history.append(dict(epoch=epoch,train_loss=1.,val_loss=1.,val_dice=dice,
                            val_precision=dice,val_recall=dice,seconds=10))
        cases.extend(dict(epoch=epoch,case=case,dice=dice,precision=dice,recall=dice,
                          tp=3,fp=1,fn=1) for case in validation)
        stage=tmp_path/"predictions"/f"epoch_{epoch:02d}"
        stage.mkdir(parents=True)
        for case in validation[:3]:
            (stage/case).touch()
    pd.DataFrame(history).to_csv(tmp_path/"training_history.csv",index=False)
    pd.DataFrame(cases).to_csv(tmp_path/"validation_cases.csv",index=False)
    pd.DataFrame([dict(gpu_util_pct=35,gpu_used_mib=200,disk_free_bytes=70e9)]).to_csv(tmp_path/"hardware.csv",index=False)
    monkeypatch.setattr(baseline,"catalog",lambda:dict.fromkeys(validation))
    monkeypatch.setattr(baseline,"render_case",lambda _run,case,*_:case+".png")
    baseline.report(tmp_path,dict(peak_working_set_mib=100,peak_gpu_allocated_mib=40,peak_gpu_reserved_mib=60))
    best=pd.read_csv(tmp_path/"best_validation_cases.csv")
    assert list(best.epoch.unique())==[1] and set(best.case)==set(validation)
    assert (tmp_path/"training_curves.png").stat().st_size>0
    assert "第 **1** 轮" in (tmp_path/"BASELINE_001_REPORT.md").read_text(encoding="utf-8")
