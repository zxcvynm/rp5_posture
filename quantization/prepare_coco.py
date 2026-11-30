"""Fetch COCO val2017 keypoint labels and only the images we use, then split them.

The calibration images (used to measure activation ranges during INT8
quantization) and the evaluation images (used to measure accuracy) never
overlap, so the accuracy numbers are not inflated.

The COCO server limits the speed of each connection (about 0.3 MB/s), so the
label archive is fetched in parallel byte ranges and the images one by one in
parallel, instead of the single 778 MB image archive.

    python -m quantization.prepare_coco --coco-dir datasets/coco
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{}"
ANN_IN_ZIP = "annotations/person_keypoints_val2017.json"
CHUNK = 4 << 20


def _get(url: str, headers=None, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except OSError as e:
            if attempt == retries - 1:
                raise RuntimeError(f"failed to fetch {url}: {e}") from e
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def download_parallel(url: str, dest: Path, workers: int) -> None:
    """Download one large file as parallel byte ranges."""
    if dest.exists():
        print(f"[skip] {dest.name} already downloaded")
        return
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    ranges = [(start, min(start + CHUNK, size) - 1) for start in range(0, size, CHUNK)]
    print(f"[download] {url} ({size >> 20} MB, {workers} connections)")
    tmp = dest.with_suffix(dest.suffix + ".part")
    done = [0]
    with open(tmp, "wb") as f:
        f.truncate(size)

        def fetch(rng):
            data = _get(url, {"Range": f"bytes={rng[0]}-{rng[1]}"})
            if len(data) != rng[1] - rng[0] + 1:
                raise RuntimeError(f"short read for bytes {rng}: server may not support ranges")
            return rng[0], data

        with ThreadPoolExecutor(workers) as ex:
            for start, data in ex.map(fetch, ranges):
                f.seek(start)
                f.write(data)
                done[0] += 1
                if done[0] % 10 == 0 or done[0] == len(ranges):
                    print(f"  {done[0]}/{len(ranges)} chunks", flush=True)
    tmp.rename(dest)


def extract_annotations(coco_dir: Path) -> Path:
    ann = coco_dir / ANN_IN_ZIP
    if not ann.exists():
        print(f"[extract] {ANN_IN_ZIP}")
        ann.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(coco_dir / "annotations_trainval2017.zip") as z, \
                z.open(ANN_IN_ZIP) as src, open(ann, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return ann


def make_splits(ann: Path, out: Path, num_calib: int, num_eval: int, seed: int) -> dict:
    with open(ann, encoding="utf-8") as f:
        data = json.load(f)
    with_people = sorted({a["image_id"] for a in data["annotations"]
                          if a.get("num_keypoints", 0) > 0 and not a.get("iscrowd", 0)})
    files = {img["id"]: img["file_name"] for img in data["images"]}
    if num_calib + num_eval > len(with_people):
        sys.exit(f"asked for {num_calib + num_eval} images but only {len(with_people)} have people")
    rng = random.Random(seed)
    rng.shuffle(with_people)
    calib, evaluation = with_people[:num_calib], sorted(with_people[num_calib:num_calib + num_eval])
    splits = {"seed": seed,
              "calib": [files[i] for i in calib],
              "eval": evaluation,
              "eval_files": [files[i] for i in evaluation]}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=1)
    print(f"[split] {len(calib)} calibration / {len(evaluation)} evaluation images -> {out}")
    return splits


def download_images(names, images_dir: Path, workers: int) -> None:
    images_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (images_dir / n).exists()]
    print(f"[images] {len(names) - len(todo)} present, downloading {len(todo)} ({workers} connections)")

    def fetch(name):
        data = _get(IMG_URL.format(name))
        tmp = images_dir / (name + ".part")
        tmp.write_bytes(data)
        tmp.rename(images_dir / name)

    with ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(fetch, todo), 1):
            if n % 200 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} images", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coco-dir", type=Path, default=Path("datasets/coco"))
    p.add_argument("--num-calib", type=int, default=300)
    p.add_argument("--num-eval", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16, help="parallel connections")
    p.add_argument("--no-download", action="store_true",
                   help="only make the split from files already in --coco-dir")
    args = p.parse_args()

    args.coco_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if not args.no_download and not (args.coco_dir / ANN_IN_ZIP).exists():
        download_parallel(ANN_URL, args.coco_dir / "annotations_trainval2017.zip", args.workers)
    ann = extract_annotations(args.coco_dir) if not args.no_download else args.coco_dir / ANN_IN_ZIP
    splits = make_splits(ann, args.coco_dir / "splits.json", args.num_calib, args.num_eval, args.seed)
    if not args.no_download:
        download_images(splits["calib"] + splits["eval_files"], args.coco_dir / "val2017", args.workers)
    missing = [n for n in splits["calib"] + splits["eval_files"]
               if not (args.coco_dir / "val2017" / n).exists()]
    if missing:
        sys.exit(f"{len(missing)} images missing in {args.coco_dir / 'val2017'}, e.g. {missing[0]}")
    print(f"[done] in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
