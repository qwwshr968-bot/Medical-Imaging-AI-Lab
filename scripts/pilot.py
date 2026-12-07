"""Run the three-epoch Liver pilot and record local resource measurements."""
import csv
import json
import shutil
import subprocess
import time
from datetime import datetime

from src.experiment import config_text, fingerprint, read_baseline
from src.imaging import ROOT
from src.training import atomic_json, launch, process_start


def raw_inventory():
    return {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted((ROOT / "data/raw").rglob("*")) if p.is_file()}


def monitor(run):
    command=["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits", "-i", "0"]
    start=time.perf_counter()
    with (run/"gpu_samples.csv").open("x", newline="", encoding="utf-8") as out:
        writer=csv.writer(out)
        writer.writerow(["time_local","elapsed_seconds","device_used_mib","device_total_mib","gpu_util_pct","gpu_temp_c","disk_free_bytes"])
        while True:
            status=json.loads((run/"status.json").read_text(encoding="utf-8"))
            if status["state"]=="complete":
                return status
            if status["state"]!="running" or process_start(status["pid"])!=status["created"]:
                raise RuntimeError(f"Pilot 未完成，请查看 {run}/worker.log")
            device=subprocess.check_output(command, text=True, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
            writer.writerow([datetime.now().isoformat(timespec="seconds"),round(time.perf_counter()-start,3),
                             *[s.strip() for s in device.strip().split(",")],shutil.disk_usage(ROOT).free])
            out.flush()
            time.sleep(2)


def main():
    baseline=read_baseline()
    cfg={**baseline,"epochs":3}
    prior=raw_inventory()
    disk_before=shutil.disk_usage(ROOT).free
    print(config_text(cfg),flush=True)
    run=launch("pilot",cfg,authorized_sha256=fingerprint(cfg))
    print(f"Pilot run: {run}",flush=True)
    atomic_json(ROOT/"work/phase55-pilot.json",{"run":str(run)})
    status=monitor(run)
    current=raw_inventory()
    atomic_json(run/"pilot_resources.json",{**status,"disk_free_before_bytes":disk_before,
                "disk_free_after_bytes":shutil.disk_usage(ROOT).free,
                "run_bytes":sum(p.stat().st_size for p in run.rglob("*") if p.is_file()),
                "raw_inventory_items":len(prior),"raw_inventory_unchanged":prior==current})
    if prior!=current:
        raise RuntimeError("原始数据文件名、大小或修改时间发生变化")
    print("Pilot complete",flush=True)


if __name__=="__main__":
    main()
