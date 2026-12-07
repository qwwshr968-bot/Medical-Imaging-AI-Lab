"""Spatial conventions: NiBabel RAS+, array dimensions x,y,z after reorientation."""
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
def find_dataset(raw):
    default=raw/"Task03_Liver"
    manifests=[default/"dataset.json",*sorted(raw.glob("*/dataset.json"))]
    for manifest in dict.fromkeys(manifests):
        if manifest.is_file():
            metadata=json.loads(manifest.read_text(encoding="utf-8-sig"))
            if metadata.get("name")=="Liver" and all((manifest.parent/folder).is_dir() for folder in ("imagesTr","labelsTr","imagesTs")):
                return manifest.parent
    raise FileNotFoundError(f"找不到 Task03 Liver。请检查 {raw} 下的 dataset.json 和三个数据目录")

DATA = find_dataset(ROOT / "data/raw")
RUNS = ROOT / "outputs/runs"
PLANES = {"轴位": (2, "L", "R", "A", "P"), "冠状位": (1, "L", "R", "S", "I"), "矢状位": (0, "P", "A", "S", "I")}

def catalog():
    meta = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    if meta["labels"] != {"0":"background","1":"liver","2":"cancer"}:
        raise ValueError("未知的参考标签编码")
    return {Path(r["image"]).name: (DATA / r["image"], DATA / r["label"]) for r in meta["training"]}

def grid(ct, mask):
    if len(ct.shape) != 3 or ct.shape != mask.shape or not np.allclose(ct.affine, mask.affine, atol=1e-4, rtol=0):
        raise ValueError("CT 与 Mask 物理空间不一致")
    if ct.header.get_xyzt_units()[0] != mask.header.get_xyzt_units()[0]:
        raise ValueError("空间单位不一致")

def volume(path):
    image = nib.load(path)
    if len(image.shape) != 3 or not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3,:3])) < 1e-10:
        raise ValueError("需要有效的三维 NIfTI")
    return image

def arrays(ct_path, label_path=None):
    ct = volume(ct_path)
    image = np.asarray(nib.as_closest_canonical(ct).dataobj, dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("CT 含非有限值")
    mask = None
    if label_path:
        ref = volume(label_path)
        grid(ct, ref)
        mask = np.asanyarray(nib.as_closest_canonical(ref).dataobj)
        if not np.isin(mask,[0,1,2]).all():
            raise ValueError("非法标签值")
        mask = mask.astype(np.uint8,copy=False)
    return ct, image, mask

def plane(array, view, index):
    return np.flipud(np.take(array, index, axis=PLANES[view][0]).T)

def overlay(image, masks, level=50, width=400, alpha=.4, contour=False):
    base = np.clip((image - level + width/2)/width,0,1)
    rgb = np.repeat(base[...,None],3,axis=-1)
    for region,color in masks:
        if contour:
            region = region ^ ndimage.binary_erosion(region)
        tint = np.frombuffer(bytes.fromhex(color.lstrip("#")), dtype=np.uint8) / 255
        rgb[region] = (1-alpha)*rgb[region] + alpha*tint
    return rgb

def voxel_ml(image):
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("体积计算要求 NIfTI 空间单位为 mm")
    return abs(np.linalg.det(image.affine[:3,:3]))/1000

