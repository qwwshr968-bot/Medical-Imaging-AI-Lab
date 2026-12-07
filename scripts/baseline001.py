"""Launch the authorized Baseline 001 configuration in a detached worker."""
import argparse
from pathlib import Path

import torch

from src.experiment import BASELINE_001_SHA256, read_baseline_001
from src.training import launch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path,help="Resume an authorized last_checkpoint.pt from Baseline 001")
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Baseline 001 需要可用的 CUDA GPU")
    if args.resume is not None and (args.resume.name!="last_checkpoint.pt" or not args.resume.is_file()):
        raise ValueError("恢复须指定同一实验已保存的 last_checkpoint.pt")
    run=launch("baseline",read_baseline_001(),args.resume.resolve() if args.resume else None,
               authorized_sha256=BASELINE_001_SHA256,experiment="Baseline 001")
    print(run,flush=True)


if __name__=="__main__":
    main()
