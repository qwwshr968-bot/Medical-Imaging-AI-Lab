from pathlib import Path
import json
import shutil
import subprocess
import sys
import matplotlib
matplotlib.use("Agg")
import nibabel as nib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from src.imaging import ROOT,DATA,RUNS,catalog,arrays,overlay,plane,grid,volume
from src.explorer import display,read_case
from src.preparation import splits,prepare,augment
from src.experiment import PREPROCESSING,config_text,differences,effective_config,fingerprint,read_baseline
from src.training import CASE_COUNTS,launch,process_start
from src.evaluation import inference,evaluate,compare,new_output
from src.ui_language import tr

st.set_page_config(page_title="Medical Imaging AI Lab",layout="wide")
PAGES=["工作台","病例浏览","数据准备","训练中心","模型评价","推理","标注比较","实验管理","系统日志"]
st.sidebar.selectbox("Language / 语言 / 言語", ["中文", "English", "日本語"], key="ui_language")
page=st.sidebar.radio("Medical Imaging AI Lab",PAGES,format_func=tr,key="active_page")
groups=splits()
files=catalog()

def runs():
    return sorted((p for p in RUNS.glob("*") if (p/"run_metadata.json").exists()),reverse=True)

def state(run):
    path=run/"status.json"
    result=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"state":"starting"}
    if result["state"] in {"running","finalizing"} and (process_start(result["pid"]) is None or
                                        result.get("created")!=process_start(result["pid"])):
        return {"state":"error","detail":tr("进程已结束，可从最近完整轮次恢复")}
    return result

def choose_model():
    models=[p for run in runs() for p in run.glob("*_checkpoint.pt")]
    if st.checkbox(tr("从本地路径加载兼容的 Checkpoint")):
        name=st.text_input(tr("Checkpoint 路径"))
        return Path(name.strip('"')) if name else None
    return st.selectbox(tr("本地模型权重"),models,format_func=lambda p:p.parent.name+" / "+p.name) if models else None

def choose_case():
    group=st.radio(tr("病例集合"),["训练","验证","挑战推理","方向体模"],horizontal=True,key="case_collection",format_func=tr)
    if group=="方向体模":
        return (ROOT/"outputs/orientation_ct.nii.gz",ROOT/"outputs/orientation_mask.nii.gz")
    if group=="挑战推理":
        cases=sorted(p for p in (DATA/"imagesTs").glob("*.nii.gz") if not p.name.startswith("."))
        ct=st.selectbox(tr("病例 · 无公开标签"),cases,format_func=lambda p:p.name)
        return ct,None
    case=st.selectbox(tr("病例 · 有参考标签"),groups["train" if group=="训练" else "val"])
    return files[case]

def dashboard():
    a,b,c=st.columns(3)
    a.metric(tr("训练 / 验证 / 内部测试"),"92 / 19 / 20")
    b.metric("CUDA",torch.cuda.get_device_name() if torch.cuda.is_available() else tr("不可用"))
    c.metric(tr("磁盘可用"),f"{shutil.disk_usage(ROOT).free/1e9:.1f} GB")
    if torch.cuda.is_available():
        free,total=torch.cuda.mem_get_info()
        st.caption(tr("GPU 空闲 {free:.0f} / {total:.0f} MiB", "Free GPU memory {free:.0f} / {total:.0f} MiB",
                      "GPU空きメモリ {free:.0f} / {total:.0f} MiB",free=free/2**20,total=total/2**20)
                   +f" · Python {sys.version.split()[0]} · PyTorch {torch.__version__}")
    st.caption(tr("Phase 0 硬件记录 · Windows 11 · Intel i7-14650HX · 32 GiB RAM"))
    st.write(tr("Task03 Liver · {labeled} 例带标签 CT · {challenge} 例挑战 CT",
                "Task03 Liver · {labeled} labeled CT cases · {challenge} challenge CT cases",
                "Task03 Liver · ラベル付きCT {labeled}件 · チャレンジCT {challenge}件",
                labeled=len(files),challenge=len(list((DATA/'imagesTs').glob('liver_*.nii.gz')))))
    baseline=[r for r in runs() if "-baseline-" in r.name and (r/"best_checkpoint.pt").exists()]
    st.subheader(tr("正式模型"))
    st.write(baseline[0].name if baseline else tr("等待正式实验"))
    st.subheader(tr("最近任务"))
    st.dataframe([{tr("实验"):r.name,tr("状态"):state(r)["state"]} for r in runs()[:8]],hide_index=True)

def preparation():
    st.dataframe(pd.read_csv(ROOT/"configs/splits.csv").groupby("split").size().rename(tr("病例数")))
    default=read_baseline()
    cfg={**default,**st.session_state.get("preprocessing_changes",{})}
    left,right=st.columns(2)
    cfg["hu"]=list(left.slider(tr("HU 截断"),-1024,1200,tuple(cfg["hu"])))
    if cfg["hu"][0]>=cfg["hu"][1]:
        st.error(tr("HU 下界须小于上界"))
        return
    cfg["size"]=right.selectbox(tr("二维输入尺寸"),[256,512],index=[256,512].index(cfg["size"]))
    cfg["slices_per_case"]=st.number_input(tr("每病例每轮采样切片数"),min_value=1,value=cfg["slices_per_case"])
    cfg["positive_fraction"]=st.slider(tr("训练阳性切片比例"),.1,.9,float(cfg["positive_fraction"]))
    cfg["rotation_deg"]=st.slider(tr("随机旋转上限（度）"),0,15,int(cfg["rotation_deg"]))
    cfg["scale_delta"]=st.slider(tr("缩放扰动"),0.,.15,float(cfg["scale_delta"]))
    cfg["noise"]=st.slider(tr("训练噪声标准差"),0.,.05,float(cfg["noise"]))
    cfg["intensity_delta"]=st.slider(tr("强度偏移上限"),0.,.1,float(cfg["intensity_delta"]))
    st.session_state.preprocessing_changes={k:cfg[k] for k in PREPROCESSING if cfg[k]!=default[k]}
    st.caption(tr("预处理修改仅用于本页预览。需要训练采用这些修改时，请在训练中心显式带入。"))
    case=st.selectbox(tr("训练病例"),groups["train"])
    ct,mask=files[case]
    _,image,labels=read_case(ct,mask,tuple(p.stat().st_mtime_ns for p in (ct,mask)))
    k=st.slider(tr("轴位层"),0,image.shape[2]-1,image.shape[2]//2)
    x,y=prepare(image,labels,[k],cfg)
    ax,ay=augment(x,y,cfg)
    for col,pic,seg,title in zip(st.columns(2),(x,ax),(y,ay),("预处理","同步增强")):
        col.image(overlay(pic[0,0].numpy()[::-1],[(seg[0,0].numpy()[::-1]>0,"#18ab78")],.5,1),caption=tr(title))

def review_config(kind,default,cfg,action):
    train_count,val_count=CASE_COUNTS[kind]
    st.caption(tr("训练 {train} 例 · 验证 {val} 例 · 每例每轮 {slices} 张训练切片",
                  "{train} training cases · {val} validation cases · {slices} slices per case per epoch",
                  "学習 {train} 例 · 検証 {val} 例 · 1症例・1エポックあたり {slices} スライス",
                  train=train_count,val=val_count,slices=cfg["slices_per_case"]))
    if kind=="overfit":
        st.caption(tr("同一批切片反复拟合 · 关闭增强"))
    with st.expander(tr("默认配置 · configs/baseline.yaml")):
        st.code(config_text(default),language="json")
    st.markdown(tr("**本次有效配置 · 实验目录将保存同一份 config.yaml**"))
    st.code(config_text(cfg),language="json")
    changes=differences(default,cfg)
    if changes:
        st.table([{tr("参数"):k,tr("方案默认值"):json.dumps(a),tr("本次有效值"):json.dumps(b)} for k,(a,b) in changes.items()])
    else:
        st.caption(tr("与 Baseline 默认配置一致"))
    digest=fingerprint(cfg)
    st.caption(tr("配置 SHA-256 · {sha}","Configuration SHA-256 · {sha}","設定 SHA-256 · {sha}",sha=digest))
    approved=True
    if kind=="baseline":
        if changes:
            approved=st.checkbox(tr("我确认使用上表中的非方案参数"),key=f"deviations-{action}-{fingerprint(default)}-{digest}")
        authorized=st.checkbox(tr("我已授权按上方配置执行本次正式训练"),key=f"authorize-{action}-{digest}")
        approved=approved and authorized
    return digest,approved


def training():
    default=read_baseline()
    kind=st.selectbox(tr("实验类型"),["smoke","overfit","baseline"])
    cfg=dict(default)
    changes=st.session_state.get("preprocessing_changes",{})
    if changes and st.checkbox(tr("带入数据准备页的预处理修改"),key=f"apply-preprocessing-{kind}"):
        cfg.update(changes)
    if kind=="smoke":
        cfg["epochs"]=1
    if kind=="overfit":
        cfg.update(batch=4,lr=.001,epochs=60,slices_per_case=4,rotation_deg=0,scale_delta=0.,
                   noise=0.,intensity_delta=0.,ap_flip=False)
    key=f"{kind}-{fingerprint(default)}"
    a,b,c=st.columns(3)
    cfg["batch"]=a.number_input("Batch size",min_value=1,value=cfg["batch"],key=key+"-batch")
    cfg["lr"]=b.number_input(tr("学习率"),min_value=.000001,value=cfg["lr"],format="%.6f",key=key+"-lr")
    cfg["epochs"]=c.number_input("Epoch",min_value=1,value=cfg["epochs"],key=key+"-epochs")
    cfg["patience"]=st.number_input("Early stopping",min_value=1,value=cfg["patience"],key=key+"-patience")
    digest,confirmed=review_config(kind,default,cfg,"new")
    if st.button(tr("开始训练"),disabled=not confirmed):
        st.success(str(launch(kind,cfg,authorized_sha256=digest)))
    history=runs()
    if not history:
        return
    r=st.selectbox(tr("任务"),history,format_func=lambda p:p.name)
    if st.button(tr("停止此任务"),disabled=state(r)["state"]!="running"):
        (r/"STOP").touch()
    if state(r)["state"] in {"stopped","error"} and (r/"last_checkpoint.pt").exists():
        with st.expander(tr("恢复任务前核对已保存的配置")):
            meta=json.loads((r/"run_metadata.json").read_text(encoding="utf-8"))
            saved=effective_config(json.loads((r/"config.yaml").read_text(encoding="utf-8")))
            resume_digest,approved=review_config(meta["kind"],default,saved,r.name)
            if st.button(tr("恢复中断的任务"),disabled=not approved):
                st.success(str(launch(meta["kind"],saved,r/"last_checkpoint.pt",authorized_sha256=resume_digest,
                                      experiment=meta.get("experiment"))))
    @st.fragment(run_every=5)
    def monitor():
        status=state(r)
        st.write(status)
        if (r/"progress.json").exists() and status["state"]=="running":
            progress=json.loads((r/"progress.json").read_text(encoding="utf-8"))
            stage=tr("训练" if progress["phase"]=="train" else "验证")
            fraction=progress["cases_done"]/progress["cases_total"]
            st.progress(fraction,text=tr("第 {epoch} / {max_epochs} 轮 · {stage} {cases_done} / {cases_total} 例",
                                         "Epoch {epoch} / {max_epochs} · {stage} {cases_done} / {cases_total} cases",
                                         "エポック {epoch} / {max_epochs} · {stage} {cases_done} / {cases_total} 症例",
                                         stage=stage,**progress))
            hours,minutes=divmod(round(progress["eta_seconds"]/60),60)
            source=tr("近期轮次实测" if progress["eta_from_completed_epochs"] else "Pilot 外推")
            st.caption(tr("预计距最大轮数还有 {h} 小时 {m} 分钟（{source}）。已连续 {stale} 轮未提高。",
                          "Estimated to epoch limit: {h} h {m} min ({source}). Epochs without improvement: {stale}.",
                          "最大エポックまでの推定：{h} 時間 {m} 分（{source}）。改善なし：{stale} エポック。",
                          h=hours,m=minutes,source=source,stale=progress["epochs_without_improvement"]))
        if (r/"hardware.csv").exists():
            hardware=pd.read_csv(r/"hardware.csv")
            if not hardware.empty:
                latest=hardware.iloc[-1]
                st.caption(tr("GPU 利用率 {gpu:.0f}% · 设备显存 {vram:.0f} MiB · 进程 RAM {ram:.0f} MiB · 磁盘可用 {disk:.1f} GB",
                              "GPU utilization {gpu:.0f}% · VRAM used {vram:.0f} MiB · RAM {ram:.0f} MiB · Disk free {disk:.1f} GB",
                              "GPU使用率 {gpu:.0f}% · VRAM使用量 {vram:.0f} MiB · RAM {ram:.0f} MiB · ディスク空き {disk:.1f} GB",
                              gpu=latest.gpu_util_pct,vram=latest.gpu_used_mib,ram=latest.process_ram_mib,disk=latest.disk_free_bytes/1e9))
        elif torch.cuda.is_available():
            free,total=torch.cuda.mem_get_info()
            st.caption(tr("GPU 可用 {free:.0f} / {total:.0f} MiB","GPU free {free:.0f} / {total:.0f} MiB",
                          "GPU空き {free:.0f} / {total:.0f} MiB",free=free/2**20,total=total/2**20))
        if (r/"training_history.csv").exists():
            h=pd.read_csv(r/"training_history.csv").set_index("epoch")
            st.caption(tr("训练 Loss · 分层采样的切片，按实验配置增强"))
            st.line_chart(h.train_loss)
            if h.val_loss.notna().any():
                st.caption(tr("验证 Loss · 完整体积、无增强，与训练 Loss 的采样分布不同"))
                st.line_chart(h.val_loss)
            if h.val_dice.notna().any():
                st.line_chart(h.val_dice)
                st.write(tr("最佳验证 Dice {dice:.4f} · epoch {epoch}","Best validation Dice {dice:.4f} · epoch {epoch}",
                            "最高検証 Dice {dice:.4f} · エポック {epoch}",dice=h.val_dice.max(),epoch=h.val_dice.idxmax()))
            if {"val_precision","val_recall"}<=set(h.columns) and h.val_dice.notna().any():
                st.caption(tr("验证 Precision / Recall（病例均值）"))
                st.line_chart(h[["val_precision","val_recall"]])
            st.caption(f'{tr("学习率")} {h.learning_rate.iloc[-1]:g}')
        if (r/"BASELINE_001_REPORT.md").exists():
            st.download_button(tr("下载 Baseline 001 实验报告"),(r/"BASELINE_001_REPORT.md").read_bytes(),"BASELINE_001_REPORT.md")
        if (r/"worker.log").exists():
            st.code((r/"worker.log").read_text(encoding="utf-8",errors="replace")[-3500:])
    monitor()

def difference(ct,ref,pred):
    orig,image,true=read_case(ct,ref,tuple(p.stat().st_mtime_ns for p in (ct,ref)))
    predicted=volume(pred)
    grid(orig,predicted)
    other=np.asarray(nib.as_closest_canonical(predicted).dataobj)
    k=st.slider(tr("差异分析轴位层"),0,image.shape[2]-1,image.shape[2]//2)
    truth=plane(true,"轴位",k)>0
    result=plane(other,"轴位",k)>0
    st.image(overlay(plane(image,"轴位",k),[(truth & result,"#00bf81"),(result & ~truth,"#f04f45"),(truth & ~result,"#407eff")]),caption=tr("绿 TP · 红 FP · 蓝 FN"))
    st.image(overlay(plane(image,"轴位",k),[(truth,"#00bf81"),(result,"#ff8222")],alpha=.9,contour=True),caption=tr("绿参考边界 · 橙预测边界"))

def evaluation():
    model=choose_model()
    subset=st.selectbox(tr("评价集合"),["val_first","val","test"],format_func=lambda name:tr({"val_first":"验证首例（调试）","val":"完整验证集","test":"内部测试集"}[name]))
    ok=subset!="test" or st.checkbox(tr("最终方案已冻结，确认解锁内部测试集"))
    if st.button(tr("执行完整病例评价"),disabled=not model or not ok):
        st.success(str(evaluate(model,subset,ok)))
    reports=sorted((ROOT/"outputs/analyses").glob("*/cases.csv"),reverse=True)
    if not reports:
        st.info(tr("暂无已保存的病例级评价"))
        return
    def record_label(file):
        metadata=json.loads((file.parent/"evaluation.json").read_text(encoding="utf-8"))
        count=metadata.get("case_count") or len(pd.read_csv(file,usecols=["case"]))
        return f"{file.parent.name} · {count} {tr('例','cases','例')} · {Path(metadata['checkpoint']).name}"
    file=st.selectbox(tr("评价记录"),reports,format_func=record_label)
    provenance=json.loads((file.parent/"evaluation.json").read_text())
    if provenance["subset"]=="test" and not (subset=="test" and ok):
        st.info(tr("查看内部测试结果需要解锁"))
        return
    df=pd.read_csv(file)
    st.json({**provenance,"case_count":len(df)})
    st.dataframe(df)
    st.dataframe(pd.read_csv(file.parent/"summary.csv"))
    counts,edges=np.histogram(df.dice,bins=np.linspace(0,1,11))
    st.bar_chart(pd.DataFrame({tr("Dice 区间"):[f"{x:.1f}–{y:.1f}" for x,y in zip(edges[:-1],edges[1:])],tr("病例数"):counts}).set_index(tr("Dice 区间")))
    st.scatter_chart(df.replace([np.inf,-np.inf],np.nan),x="dice",y="hd95_mm")
    st.download_button(tr("导出病例 CSV"),file.read_bytes(),"cases.csv")
    case=st.selectbox(tr("病例分析（低 Dice 优先）"),df.case.tolist())
    difference(*files[case],file.parent/case)
    region=st.text_input(tr("解剖区域"))
    category=st.selectbox(tr("错误类型"),["漏分割","误分割","肝门区域","肝脏边界","邻近组织","其他"],format_func=tr)
    note=st.text_area(tr("人工观察与可能原因"))
    if st.button(tr("保存分析记录")):
        with (file.parent/"review.jsonl").open("a",encoding="utf-8") as out:
            out.write(json.dumps(dict(case=case,region=region,category=category,note=note),ensure_ascii=False)+"\n")

def infer_page():
    model=choose_model()
    text=st.text_input(tr("本地 CT 文件路径（.nii 或 .nii.gz）"))
    prob=st.checkbox(tr("同时导出概率图"))
    post=st.checkbox(tr("另存最大连通域后处理结果"))
    if st.button(tr("运行推理"),disabled=not (model and text)):
        result=inference(Path(text.strip('"')),model,prob,post)
        st.session_state.inferred=(text.strip('"'),str(result))
    if "inferred" in st.session_state:
        path,out=st.session_state.inferred
        st.write(tr("导出目录"),out)
        display(Path(path),Path(out)/"prediction.nii.gz",binary=True)

def comparison():
    case=st.selectbox(tr("参考标签病例"),groups["train"]+groups["val"])
    path=st.text_input(tr("ITK-SNAP 标注文件路径"))
    if path:
        ct,ref=files[case]
        manual=Path(path.strip('"'))
        st.dataframe([compare(ct,ref,manual)])
        difference(ct,ref,manual)

def experiments():
    for r in runs():
        with st.expander(r.name):
            st.json(json.loads((r/"run_metadata.json").read_text()))
            st.json(json.loads((r/"config.yaml").read_text()))
            st.write([p.name for p in r.glob("*")])
            if (r/"training_history.csv").exists():
                st.dataframe(pd.read_csv(r/"training_history.csv"))

def logs():
    st.write(tr("显存不足可降低 Batch size。张量应为 N×1×H×W，输出为 N×2×H×W。空间不一致时请复核参考 CT、方向、原点与矩阵。标签值应为 0/1/2。Loss NaN 时核对输入与学习率。权重加载失败时核对模型配置。文件缺失时核对 dataset.json 和本地目录。"))
    for r in runs():
        with st.expander(r.name):
            st.json(state(r))
            if (r/"worker.log").exists():
                st.code((r/"worker.log").read_text(encoding="utf-8",errors="replace")[-5000:])

st.title(tr(page))
try:
    if page=="病例浏览":
        display(*choose_case())
    else:
        {"工作台":dashboard,"数据准备":preparation,"训练中心":training,"模型评价":evaluation,"推理":infer_page,
         "标注比较":comparison,"实验管理":experiments,"系统日志":logs}[page]()
except Exception as error:
    st.error(f"{tr('操作失败，请核对输入或查看系统日志。')}{error}")

