"""Unduh GTSRB resmi, audit citra asli, dan buat split berdasarkan track."""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
ARCHIVES = {
    "GTSRB_Final_Training_Images.zip": "f33fd80ac59bff73c82d25ab499e03a3",
    "GTSRB_Final_Test_Images.zip": "c7e4e6327067d32654124b0fe9e82185",
    "GTSRB_Final_Test_GT.zip": "fe31e9c9270bbcd7b84b7f21a9d9d9e5",
}


def download_dataset(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in ARCHIVES.items():
        target = data_dir / name
        if not target.exists():
            print(f"Mengunduh {name} ...", flush=True)
            urllib.request.urlretrieve(BASE_URL + name, target.with_suffix(".part"))
            target.with_suffix(".part").replace(target)
        digest = hashlib.md5(target.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Checksum arsip tidak sesuai: {target}")
        marker = data_dir / f".{name}.extracted"
        if not marker.exists():
            with zipfile.ZipFile(target) as archive:
                for member in archive.infolist():
                    dest = (data_dir / member.filename).resolve()
                    if not dest.is_relative_to(data_dir.resolve()):
                        raise ValueError("Path tidak aman pada arsip")
                archive.extractall(data_dir)
            marker.write_text(digest, encoding="utf-8")
        print(f"Checksum dan ekstraksi OK: {name}", flush=True)


def inspect_image(item: tuple[Path, int, str, str], data_dir: Path) -> dict:
    path, label, source, track = item
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = image.size
        digest = hashlib.sha256(
            f"{width}x{height}:".encode() + rgb.tobytes()
        ).hexdigest()
    return {
        "path": path.relative_to(data_dir).as_posix(), "label": label,
        "source": source, "track": track, "width": width,
        "height": height, "pixel_sha256": digest,
    }


def prepare(data_dir: Path, reports_dir: Path, image_size: int = 32) -> tuple[pd.DataFrame, dict]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    download_dataset(data_dir)
    train_paths = sorted((data_dir / "GTSRB/Final_Training/Images").glob("*/*.ppm"))
    items = [
        (p, int(p.parent.name), "official_train", f"{p.parent.name}/{p.stem.split('_')[0]}")
        for p in train_paths
    ]
    labels = pd.read_csv(data_dir / "GT-final_test.csv", sep=";")
    items.extend(
        (data_dir / "GTSRB/Final_Test/Images" / row.Filename,
         int(row.ClassId), "official_test", f"test/{row.Filename}")
        for row in labels.itertuples(index=False)
    )
    assert len(train_paths) == 39209 and len(labels) == 12630
    print(f"Mengaudit {len(items):,} citra asli ...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda item: inspect_image(item, data_dir), items))
    manifest = pd.DataFrame(rows)
    original = manifest.copy()
    # Hapus duplikat piksel sebelum split; test resmi mendapat prioritas.
    test_hashes = set(manifest.loc[manifest.source == "official_test", "pixel_sha256"])
    train_test_overlap = (manifest.source == "official_train") & manifest.pixel_sha256.isin(test_hashes)
    manifest = manifest.loc[~train_test_overlap].copy()
    manifest = manifest.drop_duplicates("pixel_sha256", keep="first").copy()
    manifest["split"] = "test"
    manifest.loc[manifest.source == "official_train", "split"] = "train"
    rng = np.random.default_rng(42)
    for label in range(43):
        subset = manifest[(manifest.source == "official_train") & (manifest.label == label)]
        tracks = np.array(sorted(subset.track.unique()))
        rng.shuffle(tracks)
        n_val = max(1, int(round(0.20 * len(tracks))))
        val_tracks = set(tracks[:n_val])
        manifest.loc[(manifest.label == label) & manifest.track.isin(val_tracks), "split"] = "validation"
    manifest = manifest.reset_index(drop=True)
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not set(manifest.loc[manifest.split == a, "pixel_sha256"]) & set(manifest.loc[manifest.split == b, "pixel_sha256"])
        assert not set(manifest.loc[manifest.split == a, "track"]) & set(manifest.loc[manifest.split == b, "track"])
    assert all(manifest.loc[manifest.split == split, "label"].nunique() == 43 for split in ["train", "validation", "test"])
    manifest.to_csv(reports_dir / "split_manifest.csv", index=False)
    counts = pd.crosstab(manifest.label, manifest.split).reindex(columns=["train", "validation", "test"])
    counts.to_csv(reports_dir / "class_distribution.csv")
    sizes = original.groupby(["width", "height"]).size().rename("count").reset_index()
    sizes.to_csv(reports_dir / "original_resolutions.csv", index=False)
    audit = {
        "dataset": "GTSRB", "source": "https://benchmark.ini.rub.de/",
        "download_base": BASE_URL, "archives_md5": ARCHIVES,
        "original_images": len(original), "usable_unique_images": len(manifest),
        "removed_duplicate_images": len(original) - len(manifest),
        "train_test_duplicate_images_removed": int(train_test_overlap.sum()),
        "class_count": 43, "original_unique_resolutions": len(sizes),
        "min_width": int(original.width.min()), "max_width": int(original.width.max()),
        "min_height": int(original.height.min()), "max_height": int(original.height.max()),
        "split_counts": manifest.split.value_counts().to_dict(),
        "seed": 42, "split_method": "20% track per kelas dari official_train untuk validation; official_test dipertahankan",
        "cross_split_pixel_duplicates": 0, "cross_split_track_overlap": 0,
        "preprocessing": f"RGB, equalize tiap kanal dengan PIL.ImageOps.equalize, resize bilinear {image_size}x{image_size}; nilai 0..255",
    }
    (reports_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    cache_path = data_dir / f"prepared_{image_size}.npz"
    print("Membuat array RGB setelah audit resolusi asli ...", flush=True)
    arrays = {}
    for split in ["train", "validation", "test"]:
        subset = manifest[manifest.split == split]
        images = []
        for row in subset.itertuples(index=False):
            with Image.open(data_dir / row.path) as image:
                rgb = ImageOps.equalize(image.convert("RGB"))
                images.append(np.asarray(rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)))
        arrays[f"x_{split}"] = np.stack(images)
        arrays[f"y_{split}"] = subset.label.to_numpy(dtype=np.int64)
    np.savez_compressed(cache_path, **arrays)
    print(json.dumps(audit, indent=2), flush=True)
    return manifest, audit


if __name__ == "__main__":
    prepare(ROOT / "data", ROOT / "submission/reports")
