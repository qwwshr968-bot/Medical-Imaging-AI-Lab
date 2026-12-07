"""Run the Phase 0 checks with synthetic data and a loopback-only server."""

import argparse
from datetime import datetime
from importlib import import_module, metadata
import json
import math
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = {
    "torch": "torch",
    "monai": "monai",
    "nibabel": "nibabel",
    "SimpleITK": "SimpleITK",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-image": "skimage",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "streamlit": "streamlit",
    "plotly": "plotly",
    "tensorboard": "tensorboard",
    "tqdm": "tqdm",
    "pytest": "pytest",
}


def check_python():
    assert sys.prefix != sys.base_prefix, "Run inside the project virtual environment."
    assert sys.version_info >= (3, 11)
    assert struct.calcsize("P") == 8
    return {"version": sys.version.split()[0], "executable": sys.executable}


def check_dependencies(without_torch):
    results = {}
    for distribution, module in DEPENDENCIES.items():
        if without_torch and distribution in {"torch", "monai"}:
            results[distribution] = {"status": "skip", "reason": "PyTorch-independent run requested."}
            continue
        try:
            import_module(module)
            results[distribution] = {"status": "pass", "version": metadata.version(distribution)}
        except Exception as error:
            results[distribution] = {"status": "fail", "error": str(error)}
    return results


def check_pip():
    completed = subprocess.run(
        [sys.executable, "-I", "-m", "pip", "check"],
        capture_output=True,
        text=True,
        timeout=90,
    )
    message = (completed.stdout + completed.stderr).strip()
    assert completed.returncode == 0, message
    return {"output": message}


def check_cuda():
    import torch

    assert torch.cuda.is_available(), (
        f"torch.cuda.is_available() is False; PyTorch {torch.__version__}, "
        f"CUDA build {torch.version.cuda}"
    )
    gpu = torch.cuda.get_device_properties(0)
    return {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": True,
        "device_count": torch.cuda.device_count(),
        "device_name": gpu.name,
        "vram_mib": round(gpu.total_memory / 2**20),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
    }


def check_gpu_tensor():
    import torch

    lhs = torch.full((32, 32), 2.0, device="cuda")
    rhs = torch.full((32, 32), 3.0, device="cuda")
    product = lhs @ rhs
    torch.cuda.synchronize()
    assert product.is_cuda
    torch.testing.assert_close(product, torch.full_like(product, 192.0))
    return {"device": str(product.device), "shape": list(product.shape), "sum": product.sum().item()}


def make_unet():
    from monai.networks.nets import UNet

    return UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=3,
        channels=(16, 32, 64),
        strides=(2, 2),
        num_res_units=1,
    )


def check_unet():
    model = make_unet()
    return {"class": type(model).__name__, "parameters": sum(p.numel() for p in model.parameters())}


def check_optimizer_step(device):
    import torch

    torch.manual_seed(31)
    model = make_unet().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    image = torch.randn(2, 1, 64, 64, device=device)
    target = torch.randint(0, 3, (2, 64, 64), device=device)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.zero_grad(set_to_none=True)
    logits = model(image)
    assert tuple(logits.shape) == (2, 3, 64, 64)
    assert logits.device.type == device
    loss = torch.nn.functional.cross_entropy(logits, target)
    assert math.isfinite(loss.item())
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all().item() for gradient in gradients)
    optimizer.step()
    changed = sum(
        not torch.equal(previous, parameter.detach())
        for previous, parameter in zip(before, model.parameters(), strict=True)
    )
    assert changed > 0, "Optimizer did not change any parameters."
    return {
        "device": str(logits.device),
        "input_shape": list(image.shape),
        "output_shape": list(logits.shape),
        "loss": loss.item(),
        "parameter_tensors_updated": changed,
    }


def check_nifti(directory):
    import nibabel as nib
    import numpy as np
    import SimpleITK as sitk

    voxels = np.arange(8 * 9 * 7, dtype=np.int16).reshape((8, 9, 7))
    affine = np.diag([0.8, 1.1, 2.5, 1.0])
    affine[:3, 3] = [10, -20, 30]
    original = directory / "nibabel.nii.gz"
    from_sitk = directory / "simpleitk.nii.gz"
    image = nib.Nifti1Image(voxels, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, original)
    read_by_nib = nib.load(original)
    np.testing.assert_array_equal(read_by_nib.dataobj, voxels)
    np.testing.assert_allclose(read_by_nib.affine, affine, atol=1e-5)
    read_by_sitk = sitk.ReadImage(str(original))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(read_by_sitk).transpose(2, 1, 0), voxels)
    np.testing.assert_allclose(read_by_sitk.GetSpacing(), [0.8, 1.1, 2.5], atol=1e-5)
    np.testing.assert_allclose(read_by_sitk.GetOrigin(), [-10, 20, 30], atol=1e-5)
    sitk.WriteImage(read_by_sitk, str(from_sitk))
    reread = nib.load(from_sitk)
    np.testing.assert_array_equal(reread.dataobj, voxels)
    np.testing.assert_allclose(reread.affine, affine, atol=1e-5)
    return {
        "shape": list(voxels.shape),
        "dtype": str(voxels.dtype),
        "spacing_mm": [round(float(value), 6) for value in reread.header.get_zooms()],
        "orientation_nibabel": list(nib.aff2axcodes(reread.affine)),
        "origin_simpleitk_lps": list(read_by_sitk.GetOrigin()),
        "voxel_values_and_affine_match": True,
    }


def check_streamlit(directory):
    app = directory / "smoke_app.py"
    app.write_text('import streamlit as st\nst.write("Phase 0 smoke test")\n', encoding="utf-8")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    log_path = directory / "streamlit.log"
    command = [
        sys.executable, "-I", "-m", "streamlit", "run", str(app),
        "--server.address", "127.0.0.1", "--server.port", str(port),
        "--server.headless", "true", "--server.fileWatcherType", "none",
        "--browser.gatherUsageStats", "false",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=directory, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    with opener.open(f"{url}/_stcore/health", timeout=2) as response:
                        health_status = response.status
                        health_body = response.read().strip().decode("utf-8")
                    with opener.open(url, timeout=2) as response:
                        root_status = response.status
                    assert (health_status, health_body, root_status) == (200, "ok", 200)
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"Streamlit did not become healthy. See {log_path}")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
    return {
        "url": url,
        "health_status": health_status,
        "health_body": health_body,
        "root_status": root_status,
        "process_stopped": process.poll() is not None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--without-torch", action="store_true",
        help="Run the checks that are independent of PyTorch and MONAI.",
    )
    args = parser.parse_args()
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="verify-", dir=work))
    results = {}

    def run(name, check, *values):
        start = time.perf_counter()
        try:
            details = check(*values)
        except Exception:
            results[name] = {"status": "fail", "error": traceback.format_exc()}
        else:
            results[name] = {"status": "pass", "details": details}
        results[name]["seconds"] = round(time.perf_counter() - start, 3)
        print(f"{results[name]['status'].upper():4} {name}", flush=True)

    run("python", check_python)
    imports = check_dependencies(args.without_torch)
    bad_imports = any(item["status"] == "fail" for item in imports.values())
    results["imports"] = {"status": "fail" if bad_imports else "pass", "details": imports}
    run("pip_check", check_pip)
    if args.without_torch:
        for name in ("cuda", "gpu_tensor", "monai_unet", "optimizer_step"):
            results[name] = {"status": "skip", "reason": "PyTorch-independent run requested."}
    else:
        run("cuda", check_cuda)
        if results["cuda"]["status"] == "pass":
            run("gpu_tensor", check_gpu_tensor)
        else:
            results["gpu_tensor"] = {"status": "skip", "reason": "CUDA check failed."}
        run("monai_unet", check_unet)
        device = "cuda" if results["cuda"]["status"] == "pass" else "cpu"
        run("optimizer_step", check_optimizer_step, device)
    run("nifti_round_trip", check_nifti, directory)
    run("streamlit", check_streamlit, directory)
    report = directory / "results.json"
    report.write_text(
        json.dumps({"time": datetime.now().astimezone().isoformat(), "checks": results}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(report)
    return int(any(result["status"] == "fail" for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
