"""Audit the local Task03 Liver dataset using read-only access."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COUNTS = {"imagesTr": 131, "labelsTr": 131, "imagesTs": 70}
EXPECTED_LABELS = {"0": "background", "1": "liver", "2": "cancer"}


def volume_names(directory):
    return {
        file.name
        for file in directory.iterdir()
        if file.is_file() and not file.name.startswith(".") and file.name.endswith(".nii.gz")
    }


def listed_names(paths, folder, issues):
    names = set()
    for entry in paths:
        path = Path(entry)
        if path.parent != Path(folder) or not path.name.endswith(".nii.gz"):
            issues.append(f"Unexpected dataset.json path: {entry}")
        if path.name in names:
            issues.append(f"Duplicate dataset.json entry: {entry}")
        names.add(path.name)
    return names


def header_information(image):
    spacing = image.header.get_zooms()[:3]
    if len(image.shape) != 3 or any(size < 1 for size in image.shape):
        raise ValueError(f"Invalid 3D shape {image.shape}")
    if not all(np.isfinite(step) and step > 0 for step in spacing):
        raise ValueError(f"Invalid voxel spacing {spacing}")
    if not np.isfinite(image.affine).all() or np.linalg.det(image.affine[:3, :3]) == 0:
        raise ValueError("Invalid voxel-to-world affine")
    return {
        "shape": list(image.shape),
        "spacing": [float(step) for step in spacing],
        "orientation": "".join(nib.aff2axcodes(image.affine)),
        "spatial_unit": image.header.get_xyzt_units()[0],
        "qform_code": int(image.header["qform_code"]),
        "sform_code": int(image.header["sform_code"]),
        "dtype": str(image.get_data_dtype()),
        "affine": image.affine.tolist(),
    }


def inspect_headers(directory, filenames, issues):
    information = {}
    for name in sorted(filenames):
        try:
            image = nib.load(directory / name)
            information[name] = header_information(image)
        except (nib.filebasedimages.ImageFileError, OSError, ValueError, TypeError) as error:
            issues.append(f"{directory.name}/{name}: {error}")
    return information


def summarize(information):
    records = list(information.values())
    summary = {"headers_read": len(records)}
    if records:
        first_name = next(iter(information))
        for field in ("orientation", "spatial_unit", "qform_code", "sform_code", "dtype"):
            summary[field] = dict(Counter(str(record[field]) for record in records))
        for field in ("shape", "spacing"):
            matrix = np.asarray([record[field] for record in records])
            summary[f"{field}_min"] = matrix.min(axis=0).tolist()
            summary[f"{field}_max"] = matrix.max(axis=0).tolist()
        summary["example"] = {"file": first_name, **information[first_name]}
    return summary


def audit(dataset):
    issues = []
    info = json.loads((dataset / "dataset.json").read_text(encoding="utf-8-sig"))
    listed = {
        "imagesTr": listed_names((entry["image"] for entry in info["training"]), "imagesTr", issues),
        "labelsTr": listed_names((entry["label"] for entry in info["training"]), "labelsTr", issues),
        "imagesTs": listed_names(info["test"], "imagesTs", issues),
    }
    names = {folder: volume_names(dataset / folder) for folder in EXPECTED_COUNTS}
    for folder, expected_count in EXPECTED_COUNTS.items():
        if len(names[folder]) != expected_count:
            issues.append(f"{folder}: found {len(names[folder])}, expected {expected_count}")
        if names[folder] != listed[folder]:
            issues.append(
                f"{folder}: missing {sorted(listed[folder] - names[folder])}; "
                f"additional {sorted(names[folder] - listed[folder])}"
            )
    if (info.get("numTraining"), info.get("numTest")) != (131, 70):
        issues.append("dataset.json split counts differ from the published counts.")
    labels = info.get("labels", {})
    if labels != EXPECTED_LABELS:
        issues.append(f"Unexpected dataset.json label mapping: {labels!r}")
    if names["imagesTr"] != names["labelsTr"]:
        issues.append("Training image and label file sets differ.")
    if names["imagesTr"] & names["imagesTs"]:
        issues.append("Train and test splits overlap.")
    for entry in info["training"]:
        if Path(entry["image"]).name != Path(entry["label"]).name:
            issues.append(f"Image and label names do not match in dataset.json: {entry}")

    headers = {
        folder: inspect_headers(dataset / folder, filenames, issues)
        for folder, filenames in names.items()
    }
    image_headers = headers["imagesTr"]
    label_headers = headers["labelsTr"]
    matched = 0
    pair_names = sorted(image_headers.keys() & label_headers.keys())
    for name in pair_names:
        image = image_headers[name]
        label = label_headers[name]
        if (
            image["shape"] == label["shape"]
            and np.allclose(image["spacing"], label["spacing"], rtol=0, atol=1e-4)
            and np.allclose(image["affine"], label["affine"], rtol=0, atol=1e-4)
        ):
            matched += 1
        else:
            issues.append(f"Image/label spatial mismatch: {name}")

    sample_labels = {}
    if pair_names:
        sample_indices = sorted({0, len(pair_names) // 2, len(pair_names) - 1})
        for index in sample_indices:
            name = pair_names[index]
            volume = nib.load(dataset / "labelsTr" / name)
            voxels = np.asarray(volume.dataobj)
            low = voxels.min().item()
            high = voxels.max().item()
            if np.issubdtype(voxels.dtype, np.integer) and 0 <= low <= high <= 2:
                sample_labels[name] = [
                    label for label in range(low, high + 1) if np.any(voxels == label)
                ]
            else:
                issues.append(f"Unexpected sampled label range or dtype: {name}, {low}–{high}")
            del voxels

    size = sum(file.stat().st_size for file in dataset.rglob("*") if file.is_file())
    return {
        "time": datetime.now().astimezone().isoformat(),
        "dataset": str(dataset),
        "dataset_json": {
            field: info.get(field)
            for field in ("name", "description", "modality", "licence", "numTraining", "numTest",
                          "labels", "reference", "release")
        },
        "top_level_entries": sorted(
            item.name for item in dataset.iterdir() if not item.name.startswith(".")
        ),
        "size_bytes": size,
        "file_counts": {folder: len(filenames) for folder, filenames in names.items()},
        "matched_geometry_pairs": matched,
        "spatial_summary": {folder: summarize(records) for folder, records in headers.items()},
        "sample_label_voxels": sample_labels,
        "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data" / "raw" / "Task03_Liver"
    )
    parser.add_argument("--json", type=Path, help="Write a new JSON report outside the dataset.")
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    if args.json and args.json.resolve().is_relative_to(dataset):
        parser.error("Place the JSON report outside the original dataset.")
    result = audit(dataset)
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.json:
        with args.json.open("x", encoding="utf-8") as report:
            report.write(serialized + "\n")
    print(serialized)
    return int(bool(result["issues"]))


if __name__ == "__main__":
    sys.exit(main())
