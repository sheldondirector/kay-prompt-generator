#!/usr/bin/env python3
"""
Filter images to keep only those with exactly one face detected.

Default behavior: copy matching images from --src to --dst.
Optional: --move (move instead of copy) or --inplace (delete non-matching in src).

Face detection methods:
- Haar cascade (default): fast, light, but can miss some faces
- DNN SSD (optional): higher recall; auto-downloads model files on first use
- MediaPipe (optional): high recall and no external downloads (models bundled)
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
from urllib.request import urlretrieve
try:
    import mediapipe as mp  # type: ignore
except Exception:  # noqa: BLE001
    mp = None  # Optional; only needed if --detector mediapipe


SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Stats:
    total: int = 0
    images_readable: int = 0
    matched: int = 0
    moved: int = 0
    copied: int = 0
    deleted: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep images with exactly one face using OpenCV Haar cascades.",
    )
    parser.add_argument("--src", required=True, help="Source directory containing images")
    parser.add_argument(
        "--dst",
        help="Destination directory for kept images (required unless --inplace)",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move matching images to --dst instead of copying",
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Delete non-matching images from --src (no --dst needed)",
    )
    parser.add_argument(
        "--min-face-size",
        type=int,
        default=60,
        help="Minimum face size in pixels (width/height) for detection",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.1,
        help="scaleFactor for Haar detectMultiScale",
    )
    parser.add_argument(
        "--min-neighbors",
        type=int,
        default=5,
        help="minNeighbors for Haar detectMultiScale",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recurse into subdirectories",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-file decisions",
    )
    parser.add_argument(
        "--detector",
        choices=["haar", "dnn", "mediapipe"],
        default="haar",
        help="Face detector: 'haar' (fast), 'dnn' (higher recall), 'mediapipe' (no downloads)",
    )
    parser.add_argument(
        "--dnn-thresh",
        type=float,
        default=0.5,
        help="Confidence threshold for DNN detector (0-1)",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str((Path(__file__).resolve().parent / "models")),
        help="Directory to cache DNN model files",
    )
    parser.add_argument(
        "--prototxt",
        type=str,
        help="Path to deploy.prototxt (override download)",
    )
    parser.add_argument(
        "--caffemodel",
        type=str,
        help="Path to res10_300x300_ssd_iter_140000.caffemodel (override download)",
    )

    args = parser.parse_args()

    if not args.inplace and not args.dst:
        parser.error("--dst is required unless --inplace is specified")
    if args.inplace and args.dst:
        parser.error("Do not combine --inplace with --dst; choose one mode")
    if args.move and args.inplace:
        parser.error("--move is not applicable with --inplace")

    return args


def iter_image_files(root: Path, recursive: bool) -> Iterable[Path]:
    if recursive:
        yield from (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    else:
        yield from (p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)


def load_haar_cascade() -> cv2.CascadeClassifier:
    cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    classifier = cv2.CascadeClassifier(cascade_path)
    if classifier.empty():
        raise RuntimeError(f"Failed to load Haar cascade at {cascade_path}")
    return classifier


def detect_faces(image_path: Path, classifier: cv2.CascadeClassifier, scale_factor: float, min_neighbors: int, min_face_size: int) -> List[Tuple[int, int, int, int]]:
    img = cv2.imread(str(image_path))
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = classifier.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(min_face_size, min_face_size),
    )
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def ensure_dnn_model(model_dir: Path) -> Tuple[Path, Path]:
    """Ensure DNN model files exist locally. Returns (prototxt, caffemodel)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    prototxt = model_dir / "deploy.prototxt"
    caffemodel = model_dir / "res10_300x300_ssd_iter_140000.caffemodel"

    if not prototxt.exists():
        # Primary URL, then fallback
        urls = [
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
            "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt",
        ]
        last_exc: Exception | None = None
        for u in urls:
            try:
                urlretrieve(u, str(prototxt))
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        if last_exc is not None and not prototxt.exists():
            raise RuntimeError(f"Failed to download prototxt: {last_exc}")

    if not caffemodel.exists():
        urls = [
            # Stable branch hosting
            "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face/dnn/face_detector/res10_300x300_ssd_iter_140000.caffemodel",
            "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face/dnn/face_detector/res10_300x300_ssd_iter_140000.caffemodel",
            # Fallbacks in main repos
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/res10_300x300_ssd_iter_140000.caffemodel",
            # FP16 variant is acceptable too
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/res10_300x300_ssd_iter_140000_fp16.caffemodel",
        ]
        last_exc: Exception | None = None
        for u in urls:
            try:
                urlretrieve(u, str(caffemodel))
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        if last_exc is not None and not caffemodel.exists():
            raise RuntimeError(
                "Failed to download caffemodel. Provide --caffemodel and --prototxt paths or retry later."
            )

    return prototxt, caffemodel


def load_dnn_net(model_dir: Path, prototxt_override: Path | None = None, caffemodel_override: Path | None = None) -> "cv2.dnn_Net":
    if prototxt_override is not None and caffemodel_override is not None:
        prototxt, caffemodel = prototxt_override, caffemodel_override
    else:
        prototxt, caffemodel = ensure_dnn_model(model_dir)
    net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
    return net


def detect_faces_dnn(image_path: Path, net: "cv2.dnn_Net", conf_threshold: float, min_face_size: int) -> List[Tuple[int, int, int, int]]:
    image = cv2.imread(str(image_path))
    if image is None:
        return []
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0), swapRB=False, crop=False)
    net.setInput(blob)
    detections = net.forward()
    boxes: List[Tuple[int, int, int, int]] = []
    for i in range(0, detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < conf_threshold:
            continue
        box = detections[0, 0, i, 3:7] * [w, h, w, h]
        (start_x, start_y, end_x, end_y) = box.astype("int")
        x, y = max(0, start_x), max(0, start_y)
        ex, ey = min(w - 1, end_x), min(h - 1, end_y)
        bw, bh = max(0, ex - x), max(0, ey - y)
        if bw >= min_face_size and bh >= min_face_size:
            boxes.append((int(x), int(y), int(bw), int(bh)))
    return boxes


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    src = Path(args.src)
    if not src.is_dir():
        raise SystemExit(f"Source directory not found: {src}")

    if not args.inplace:
        dst = Path(args.dst)
        ensure_dir(dst)
    else:
        dst = None  # type: ignore

    # Prepare detector
    mp_detector = None
    if args.detector == "haar":
        classifier = load_haar_cascade()
        dnn_net = None  # type: ignore
    elif args.detector == "dnn":
        pt_override = Path(args.prototxt) if args.prototxt else None
        cm_override = Path(args.caffemodel) if args.caffemodel else None
        if pt_override and not pt_override.exists():
            raise SystemExit(f"--prototxt not found: {pt_override}")
        if cm_override and not cm_override.exists():
            raise SystemExit(f"--caffemodel not found: {cm_override}")
        dnn_net = load_dnn_net(Path(args.model_dir), pt_override, cm_override)
        classifier = None  # type: ignore
    else:
        if mp is None:
            raise SystemExit("mediapipe is not installed. Run: pip install mediapipe")
        # Use dnn_thresh as min_detection_confidence for consistency with other detectors
        mp_detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=float(args.dnn_thresh),
        )
        classifier = None  # type: ignore
        dnn_net = None  # type: ignore
    stats = Stats()

    for img_path in iter_image_files(src, args.recursive):
        stats.total += 1
        if args.detector == "haar":
            faces = detect_faces(
                image_path=img_path,
                classifier=classifier,  # type: ignore[arg-type]
                scale_factor=args.scale_factor,
                min_neighbors=args.min_neighbors,
                min_face_size=args.min_face_size,
            )
        elif args.detector == "dnn":
            faces = detect_faces_dnn(
                image_path=img_path,
                net=dnn_net,  # type: ignore[arg-type]
                conf_threshold=args.dnn_thresh,
                min_face_size=args.min_face_size,
            )
        else:
            # MediaPipe returns relative bounding boxes
            img = cv2.imread(str(img_path))
            if img is None:
                faces = []
            else:
                h, w = img.shape[:2]
                result = mp_detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # type: ignore[union-attr]
                boxes: List[Tuple[int, int, int, int]] = []
                dets = getattr(result, "detections", None)
                if dets:
                    for det in dets:
                        bb = det.location_data.relative_bounding_box
                        x = max(0.0, float(bb.xmin)) * w
                        y = max(0.0, float(bb.ymin)) * h
                        bw = max(0.0, float(bb.width)) * w
                        bh = max(0.0, float(bb.height)) * h
                        ix, iy, ibw, ibh = int(x), int(y), int(bw), int(bh)
                        if ibw >= args.min_face_size and ibh >= args.min_face_size:
                            boxes.append((ix, iy, ibw, ibh))
                faces = boxes

        matched = len(faces) == 1
        if matched:
            stats.matched += 1
            if args.inplace:
                if args.verbose:
                    print(f"KEEP (1 face): {img_path}")
                continue
            # copy or move to dst
            assert dst is not None
            target = (dst / img_path.name)
            if args.move:
                shutil.move(str(img_path), str(target))
                stats.moved += 1
                if args.verbose:
                    print(f"MOVE (1 face): {img_path} -> {target}")
            else:
                shutil.copy2(str(img_path), str(target))
                stats.copied += 1
                if args.verbose:
                    print(f"COPY (1 face): {img_path} -> {target}")
        else:
            if args.inplace:
                # delete non-matching
                try:
                    img_path.unlink(missing_ok=True)
                    stats.deleted += 1
                    if args.verbose:
                        print(f"DELETE (faces={len(faces)}): {img_path}")
                except Exception as exc:
                    print(f"Failed to delete {img_path}: {exc}")
            else:
                if args.verbose:
                    print(f"SKIP (faces={len(faces)}): {img_path}")

    print(
        f"Processed {stats.total} images | matched=\"{stats.matched}\""
        + (f" | copied={stats.copied}" if stats.copied else "")
        + (f" | moved={stats.moved}" if stats.moved else "")
        + (f" | deleted={stats.deleted}" if stats.deleted else "")
    )


if __name__ == "__main__":
    main()


