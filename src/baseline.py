"""Run-local monitoring and final artifacts for Baseline 001."""
from contextlib import contextmanager
import csv
from datetime import datetime
import json
import shutil
import subprocess
from threading import Event, Thread

import nibabel as nib
import numpy as np

from .imaging import ROOT, arrays, catalog, grid, overlay, plane, volume


@contextmanager
def telemetry(run, working_set):
    stop=Event()

    def collect():
        command=["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"]
        with (run/"hardware.csv").open("x",newline="",encoding="utf-8") as out:
            writer=csv.writer(out)
            writer.writerow(["time_local","gpu_util_pct","gpu_used_mib","gpu_total_mib","gpu_temp_c",
                             "process_ram_mib","disk_free_bytes","monitor_error"])
            while not stop.is_set():
                error=""
                try:
                    result=subprocess.check_output(command,text=True,timeout=8,creationflags=subprocess.CREATE_NO_WINDOW)
                    gpu=[value.strip() for value in result.strip().split(",")]
                except (OSError,subprocess.SubprocessError) as exc:
                    gpu=["", "", "", ""]
                    error=str(exc)
                writer.writerow([datetime.now().isoformat(timespec="seconds"),*gpu,round(working_set(),2),
                                 shutil.disk_usage(ROOT).free,error])
                out.flush()
                stop.wait(2)

    monitor=Thread(target=collect,name="baseline-telemetry",daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stop.set()
        monitor.join(timeout=10)


def render_case(run, case, paths, epochs, best):
    import matplotlib.pyplot as plt

    original,ct,labels=arrays(*paths)
    truth=labels>0
    z=int(truth.sum(axis=(0,1)).argmax())
    y=int(np.median(np.argwhere(truth[:,:,z])[:,1]))
    fig,axes=plt.subplots(len(epochs),2,figsize=(9,3.5*len(epochs)),squeeze=False,layout="constrained")
    for epoch,panels in zip(epochs,axes):
        image=volume(run/"predictions"/f"epoch_{epoch:02d}"/case)
        grid(original,image)
        mask=np.asarray(nib.as_closest_canonical(image).dataobj)>0
        for axis,view,idx,name in zip(panels,("轴位","冠状位"),(z,y),("Axial","Coronal")):
            target=plane(truth,view,idx)
            pred=plane(mask,view,idx)
            axis.imshow(overlay(plane(ct,view,idx),[(pred & target,"#22ce90"),(pred & ~target,"#ed4337"),
                                                   (target & ~pred,"#4080fa")],alpha=.55))
            axis.set_title(f"Epoch {epoch}{' (best)' if epoch==best else ''} | {name} {idx}")
            axis.axis("off")
    fig.suptitle(f"{case} | true positive: green   false positive: red   false negative: blue")
    name=case.removesuffix(".nii.gz")+"_stages.png"
    fig.savefig(run/name,dpi=120)
    plt.close(fig)
    return name


def report(run, resources):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    h=pd.read_csv(run/"training_history.csv")
    best=int(h.loc[h.val_dice.idxmax(),"epoch"])
    final=int(h.epoch.max())
    cfg=json.loads((run/"config.yaml").read_text(encoding="utf-8"))
    meta=json.loads((run/"run_metadata.json").read_text(encoding="utf-8"))
    expected=json.loads((run/"cases.json").read_text(encoding="utf-8"))["validation"]
    cases=pd.read_csv(run/"validation_cases.csv").query("epoch == @best").copy()
    if len(cases)!=19 or set(cases.case)!=set(expected):
        raise ValueError("最佳轮次验证结果缺少固定验证病例")
    cases["iou"]=cases.tp/(cases.tp+cases.fp+cases.fn)
    cases.sort_values("dice").to_csv(run/"best_validation_cases.csv",index=False)
    scores=cases[["dice","precision","recall","iou"]].agg(["mean","median","std","count"]).T
    scores["undefined"]=len(cases)-scores["count"]
    scores.to_csv(run/"best_validation_summary.csv")
    best_row=h.loc[h.val_dice.idxmax()]
    if not np.isclose(scores.loc["dice","mean"],best_row.val_dice,rtol=0,atol=1e-12):
        raise ValueError("逐例 Dice 汇总与最佳轮次日志不一致")
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for axis,column,title in zip(axes.flat,("train_loss","val_loss","val_dice","val_precision"),
                                ("Training loss (sampled)","Validation loss (full volumes)",
                                 "Validation Dice","Validation precision and recall")):
        axis.plot(h.epoch,h[column],label=column)
        if column=="val_precision":
            axis.plot(h.epoch,h.val_recall,label="val_recall")
            axis.legend()
        axis.axvline(best,color="0.6",linestyle=":")
        axis.set(xlabel="Epoch",title=title)
    fig.savefig(run/"training_curves.png",dpi=150)
    plt.close(fig)
    available=sorted(int(p.name.split("_")[1]) for p in (run/"predictions").glob("epoch_*")
                     if all((p/case).exists() for case in expected[:3]))
    if not available or best not in available or final not in available:
        raise ValueError("缺少最佳轮次或最后轮次的阶段预测")
    picks=np.linspace(0,len(available)-1,min(len(available),5),dtype=int)
    epochs=sorted({available[i] for i in picks}|{best,final})
    files=catalog()
    figures=[render_case(run,case,files[case],epochs,best) for case in expected[:3]]
    stage_metrics=pd.read_csv(run/"validation_cases.csv")
    stage_metrics[stage_metrics.case.isin(expected[:3])].to_csv(run/"representative_case_history.csv",index=False)
    hardware=pd.read_csv(run/"hardware.csv")
    stop_reason="达到最大轮数" if final==cfg["epochs"] else "达到早停条件"
    lines=["# Baseline 001 正式实验报告", "", f"运行 `{run.name}`，源码提交 `{meta['git']}`。",
           f"训练和验证分别使用固定的 92 例和 19 例，20 例独立测试保持封存。{stop_reason}，完成 {final} 轮。",
           f"冻结配置 SHA-256 为 `{meta['authorized_config_sha256']}`，划分 SHA-256 为 `{meta['split_sha256']}`。",
           "", "## 验证结果", "",
           f"按 19 例的等权前景 Dice 选中第 **{best}** 轮，Dice **{best_row.val_dice:.4f}**，该轮验证 Loss **{best_row.val_loss:.4f}**。",
           "", "| 指标 | 病例均值 | 病例中位数 | 有限病例 | 未定义 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,row in scores.iterrows():
        lines.append(f"| {name} | {row['mean']:.4f} | {row['median']:.4f} | {int(row['count'])} | {int(row.undefined)} |")
    lines += ["", "训练 Loss 来自增强后的抽样切片，验证 Loss 来自无增强的完整体积。",
              "[逐轮指标](training_history.csv) · [最佳轮次逐例结果](best_validation_cases.csv) · [训练曲线](training_curves.png)",
              "", "## 阶段预测", "",
              "取原验证列表前 3 例，沿用 Pilot 的代表病例。对照图使用固定的原空间切面，红色为假阳性，蓝色为假阴性。过分割可结合逐轮假阳性体素数判断，条纹改善以图像人工比对为准。"]
    for name in figures:
        lines.append(f"- [{name}]({name})")
    for case in expected[:3]:
        rows=stage_metrics[stage_metrics.case==case].sort_values("epoch")
        first,last=rows.iloc[0],rows[rows.epoch==best].iloc[0]
        lines.append(f"- `{case}` 第 {int(first.epoch)} 轮到最佳轮次的假阳性体素由 {int(first.fp):,} 变为 {int(last.fp):,}，Dice 由 {first.dice:.4f} 变为 {last.dice:.4f}。")
    lines += ["", "## 资源与复现", "",
              f"各轮训练和验证计时合计 {h.seconds.sum()/3600:.2f} 小时。训练进程峰值工作集 {resources['peak_working_set_mib']:.1f} MiB，PyTorch 峰值分配 {resources['peak_gpu_allocated_mib']:.1f} MiB，峰值保留 {resources['peak_gpu_reserved_mib']:.1f} MiB。",
              f"设备利用率采样峰值 {hardware.gpu_util_pct.max():.1f}%，整卡显存采样峰值 {hardware.gpu_used_mib.max():.1f} MiB，采样时可用磁盘最少 {hardware.disk_free_bytes.min()/1e9:.2f} GB。",
              "[硬件记录](hardware.csv) · [冻结配置](config.yaml) · [病例清单](cases.json) · [运行元数据](run_metadata.json) · [最后轮次权重](last_checkpoint.pt) · [最佳权重](best_checkpoint.pt)", ""]
    if (run/"resume_state.json").exists():
        resume=json.loads((run/"resume_state.json").read_text(encoding="utf-8"))
        lines.extend(["## AMP 修订及续训记录","",
                      f"原始运行 `{meta['original_run_id']}`。第 {resume['checkpoint_epoch']} 轮检查点恢复时最佳 Dice 为 {resume['best_dice']:.5f}，早停计数为 {resume['stale']}。",
                      f"新记录轮次中 AMP 共跳过 {int(h.amp_skipped_batches.sum())} 次更新。训练 Loss 包含跳步批次的有限前向 Loss。",
                      "[批次日志](amp_batches.csv) · [恢复状态](resume_state.json) · [代码修订](code_revision.patch) · [历史日志](prior_run/)",""])
    target=run/"BASELINE_001_REPORT.md"
    tmp=target.with_suffix(".tmp")
    tmp.write_text("\n".join(lines),encoding="utf-8")
    tmp.replace(target)
