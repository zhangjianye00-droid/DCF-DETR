
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SMALL_AREA = 32 * 32  # COCO "small" threshold, the regime the paper is about

# 10 VisDrone classes; edit if your class order differs.
CLASS_NAMES = ["pedestrian", "people", "bicycle", "car", "van",
               "truck", "tricycle", "awning-tricycle", "bus", "motor"]

# BGR, distinguishable in print and colour-blind safe enough for a figure
PALETTE = [(180, 119, 31), (14, 127, 255), (44, 160, 44), (40, 39, 214),
           (189, 103, 148), (75, 86, 140), (194, 119, 227), (127, 127, 127),
           (34, 189, 188), (207, 190, 23)]

TP_COLOR = (80, 200, 80)     # BGR green  - detection that hits a GT box
FP_COLOR = (200, 200, 200)   # grey       - detection with no GT
FN_COLOR = (60, 60, 235)     # red        - GT box nobody found on this side


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def iou_matrix(a, b):
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = a[:, None, :]
    b = b[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return (inter / np.maximum(area_a + area_b - inter, 1e-9)).astype(np.float32)


def match(gt_xyxy, gt_cls, det_xyxy, det_cls, det_conf,
          iou_thr=0.5, class_aware=True):
    n_gt, n_det = len(gt_xyxy), len(det_xyxy)
    gt_matched = np.zeros(n_gt, dtype=bool)
    det_is_tp = np.zeros(n_det, dtype=bool)
    if n_gt == 0 or n_det == 0:
        return gt_matched, det_is_tp

    ious = iou_matrix(det_xyxy, gt_xyxy)
    if class_aware:
        ious = np.where(det_cls[:, None] == gt_cls[None, :], ious, 0.0)

    for d in np.argsort(-det_conf):
        row = np.where(gt_matched, -1.0, ious[d])
        g = int(np.argmax(row))
        if row[g] >= iou_thr:
            gt_matched[g] = True
            det_is_tp[d] = True
    return gt_matched, det_is_tp


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def load_yolo_labels(txt_path, w, h):
    boxes, classes = [], []
    if txt_path.exists():
        for line in txt_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, bw, bh = (float(p) for p in parts[:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h])
            classes.append(int(c))
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int32)
    return np.array(boxes, np.float32), np.array(classes, np.int32)


def load_model(weights, loader="rtdetr"):
    if loader == "yolo":
        from ultralytics import YOLO
        return YOLO(str(weights))
    from ultralytics import RTDETR
    return RTDETR(str(weights))


def predict(model, img_path, conf, imgsz, device=None, max_det=1000):
    """-> (xyxy (N,4), cls (N,), conf (N,))."""
    kw = dict(conf=conf, imgsz=imgsz, max_det=max_det, verbose=False)
    if device:
        kw["device"] = device
    r = model.predict(str(img_path), **kw)[0]
    b = r.boxes
    if b is None or len(b) == 0:
        return (np.zeros((0, 4), np.float32),
                np.zeros((0,), np.int32),
                np.zeros((0,), np.float32))
    return (b.xyxy.cpu().numpy().astype(np.float32),
            b.cls.cpu().numpy().astype(np.int32),
            b.conf.cpu().numpy().astype(np.float32))


def list_images(images_dir):
    return sorted(p for p in Path(images_dir).iterdir()
                  if p.suffix.lower() in IMG_EXT)


# --------------------------------------------------------------------------
# rank
# --------------------------------------------------------------------------
def cmd_rank(args):
    import cv2

    imgs = list_images(args.images)
    if args.limit:
        imgs = imgs[:args.limit]
    labels_dir = Path(args.labels)

    model_a = load_model(args.model_a, args.loader)
    model_b = load_model(args.model_b, args.loader)

    rows = []
    for i, p in enumerate(imgs, 1):
        im = cv2.imread(str(p))
        if im is None:
            print(f"skip unreadable {p.name}", file=sys.stderr)
            continue
        h, w = im.shape[:2]
        gt, gt_cls = load_yolo_labels(labels_dir / (p.stem + ".txt"), w, h)

        da = predict(model_a, p, args.conf, args.imgsz, args.device)
        db = predict(model_b, p, args.conf, args.imgsz, args.device)
        ma, tpa = match(gt, gt_cls, *da, iou_thr=args.iou,
                        class_aware=not args.class_agnostic)
        mb, tpb = match(gt, gt_cls, *db, iou_thr=args.iou,
                        class_aware=not args.class_agnostic)

        gain_mask = mb & ~ma
        loss_mask = ma & ~mb
        gain, loss = int(gain_mask.sum()), int(loss_mask.sum())
        fp_a, fp_b = int((~tpa).sum()), int((~tpb).sum())

        areas = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
                 if len(gt) else np.zeros(0))
        small_gain = int((gain_mask & (areas < SMALL_AREA)).sum()) if len(gt) else 0

        # which classes B recovers - Table 1 says truck, van and tricycle
        # move most, so a scene whose gains sit there ties figure to table
        gain_classes = "|".join(
            f"{CLASS_NAMES[c] if c < len(CLASS_NAMES) else c}:{n}"
            for c, n in sorted(
                zip(*np.unique(gt_cls[gain_mask], return_counts=True)),
                key=lambda t: -t[1])) if gain else ""

        _, _, _, _, win_fn_a, win_fn_b, win_n = best_contrast_window(
            gt, ma, mb, w, h, args.window_frac)

        # reward what B finds, punish what it drops and any extra clutter
        score = gain - 2.0 * loss - 0.25 * max(0, fp_b - fp_a)
        legible = args.min_gt <= len(gt) <= args.max_gt

        rows.append(dict(
            name=p.name, n_gt=len(gt), gain=gain, small_gain=small_gain,
            gain_classes=gain_classes,
            fn_a=int((~ma).sum()), fn_b=int((~mb).sum()),
            win_fn_a=win_fn_a, win_fn_b=win_fn_b, win_n=win_n,
            loss=loss, fp_a=fp_a, fp_b=fp_b,
            recall_a=round(float(ma.mean()) if len(gt) else 0.0, 4),
            recall_b=round(float(mb.mean()) if len(gt) else 0.0, 4),
            score=round(float(score), 2), legible=int(legible)))

        if i % 25 == 0:
            print(f"  {i}/{len(imgs)}", file=sys.stderr)

    rows.sort(key=lambda r: (r["legible"], r["score"], r["small_gain"]),
              reverse=True)
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    print(f"\nwrote {args.out}  ({len(rows)} images)")
    print("\ntop candidates (legible ones first):")
    print(f"{'image':<38}{'n_gt':>6}{'gain':>6}{'small':>7}{'loss':>6}{'score':>8}")
    for r in rows[:20]:
        print(f"{r['name']:<38}{r['n_gt']:>6}{r['gain']:>6}"
              f"{r['small_gain']:>7}{r['loss']:>6}{r['score']:>8}")
    drama = [r for r in rows
             if r["loss"] == 0 and r["fn_b"] <= 3 and 12 <= r["n_gt"] <= 45]
    drama.sort(key=lambda r: r["fn_a"] - r["fn_b"], reverse=True)
    if drama:
        print("\nbiggest visible contrast (B almost clean, A visibly missing):")
        print(f"{'image':<38}{'n_gt':>6}{'miss_A':>8}{'miss_B':>8}")
        for r in drama[:12]:
            print(f"{r['name']:<38}{r['n_gt']:>6}{r['fn_a']:>8}{r['fn_b']:>8}")

    clean = [r for r in rows if r["win_fn_b"] == 0 and r["win_fn_a"] >= 2]
    clean.sort(key=lambda r: (r["win_fn_a"], r["win_n"]), reverse=True)
    if clean:
        print("\nclean-right crops -- inside the cropped window B misses "
              "nothing and A misses this many:")
        print(f"{'image':<38}{'miss_A':>8}{'miss_B':>8}{'n_in_crop':>11}")
        for r in clean[:15]:
            print(f"{r['name']:<38}{r['win_fn_a']:>8}{r['win_fn_b']:>8}"
                  f"{r['win_n']:>11}")
    else:
        print("\nno crop found where B misses nothing -- loosen --window-frac")

    print("\nLook at the top ~20 by eye.  A high score on a 300-object scene "
          "still renders as an unreadable wall of boxes at column width.")


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------
def dashed_rect(img, p1, p2, color, thickness=2, dash=7):
    import cv2
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def best_crop(gain_boxes, w, h, frac=0.5, stride_div=20):
    cw, ch = int(w * frac), int(h * frac)
    if len(gain_boxes) == 0:
        return (w - cw) // 2, (h - ch) // 2, cw, ch
    cx = (gain_boxes[:, 0] + gain_boxes[:, 2]) / 2
    cy = (gain_boxes[:, 1] + gain_boxes[:, 3]) / 2
    sx, sy = max(1, w // stride_div), max(1, h // stride_div)
    best, best_n = (0, 0), -1
    for x in range(0, max(1, w - cw + 1), sx):
        for y in range(0, max(1, h - ch + 1), sy):
            n = int(((cx >= x) & (cx <= x + cw) &
                     (cy >= y) & (cy <= y + ch)).sum())
            if n > best_n:
                best, best_n = (x, y), n
    return best[0], best[1], cw, ch


def best_contrast_window(gt, ma, mb, w, h, frac=0.34, stride_div=24, min_gt=4):
    cw, ch = int(w * frac), int(h * frac)
    fallback = ((w - cw) // 2, (h - ch) // 2, cw, ch, 0, 0, 0)
    if len(gt) == 0:
        return fallback
    cx = (gt[:, 0] + gt[:, 2]) / 2
    cy = (gt[:, 1] + gt[:, 3]) / 2
    sx, sy = max(1, w // stride_div), max(1, h // stride_div)
    best, best_score = None, -1e9
    for x in range(0, max(1, w - cw + 1), sx):
        for y in range(0, max(1, h - ch + 1), sy):
            inw = (cx >= x) & (cx <= x + cw) & (cy >= y) & (cy <= y + ch)
            n_in = int(inw.sum())
            if n_in < min_gt:
                continue
            fa = int((inw & ~ma).sum())
            fb = int((inw & ~mb).sum())
            # a single miss on the right costs more than a hit on the left
            score = fa - 3.0 * fb + 0.1 * n_in
            if score > best_score:
                best_score, best = score, (x, y, cw, ch, fa, fb, n_in)
    return best if best is not None else fallback


def draw_panel(im, dets, det_is_tp, gt, gt_matched, args):
    import cv2
    out = im.copy()
    xyxy, cls, _ = dets
    for i in range(len(xyxy)):
        if args.hide_fp and not det_is_tp[i]:
            continue
        x1, y1, x2, y2 = xyxy[i].astype(int)
        if args.color_by_class:
            c = PALETTE[int(cls[i]) % len(PALETTE)]
        else:
            c = TP_COLOR if det_is_tp[i] else FP_COLOR
        cv2.rectangle(out, (x1, y1), (x2, y2), c, args.thickness)
    if args.show_fn:
        for j in range(len(gt)):
            if not gt_matched[j]:
                x1, y1, x2, y2 = gt[j].astype(int)
                dashed_rect(out, (x1, y1), (x2, y2), FN_COLOR, args.thickness)
    return out


def cmd_render(args):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels_dir = Path(args.labels)
    images_dir = Path(args.images)
    model_a = load_model(args.model_a, args.loader)
    model_b = load_model(args.model_b, args.loader)

    panels = []
    for name in args.names:
        p = images_dir / name
        im = cv2.imread(str(p))
        if im is None:
            raise SystemExit(f"cannot read {p}")
        h, w = im.shape[:2]
        gt, gt_cls = load_yolo_labels(labels_dir / (p.stem + ".txt"), w, h)

        da = predict(model_a, p, args.conf, args.imgsz, args.device)
        db = predict(model_b, p, args.conf, args.imgsz, args.device)
        ma, tpa = match(gt, gt_cls, *da, iou_thr=args.iou)
        mb, tpb = match(gt, gt_cls, *db, iou_thr=args.iou)

        pa = draw_panel(im, da, tpa, gt, ma, args)
        pb = draw_panel(im, db, tpb, gt, mb, args)

        if args.crop == "auto":
            x, y, cw, ch = best_crop(gt[mb & ~ma], w, h, args.crop_frac)
            pa, pb = pa[y:y + ch, x:x + cw], pb[y:y + ch, x:x + cw]
        elif args.crop == "contrast":
            x, y, cw, ch, fa, fb, _ = best_contrast_window(
                gt, ma, mb, w, h, args.crop_frac)
            print(f"  {p.name}: crop shows {fa} missed by A, {fb} by B")
            pa, pb = pa[y:y + ch, x:x + cw], pb[y:y + ch, x:x + cw]

        panels.append((cv2.cvtColor(pa, cv2.COLOR_BGR2RGB),
                       cv2.cvtColor(pb, cv2.COLOR_BGR2RGB),
                       f"{p.stem}  gain={int((mb & ~ma).sum())}"))

    n = len(panels)
    fig, axes = plt.subplots(n, 2, figsize=(args.width, args.width / 2 * n * 0.62))
    axes = np.atleast_2d(axes)
    for r, (pa, pb, tag) in enumerate(panels):
        for c, img in enumerate((pa, pb)):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
        if args.debug_titles:
            axes[r, 0].set_ylabel(tag, fontsize=5)
    axes[0, 0].set_title(args.title_a, fontsize=8)
    axes[0, 1].set_title(args.title_b, fontsize=8)
    fig.subplots_adjust(wspace=0.015, hspace=0.015,
                        left=0.005, right=0.995, top=0.94, bottom=0.005)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.01)
    print(f"wrote {args.out}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--images", required=True)
        q.add_argument("--labels", required=True)
        q.add_argument("--model-a", required=True, help="the weaker model, left column")
        q.add_argument("--model-b", required=True, help="ADR-DETR, right column")
        q.add_argument("--conf", type=float, default=0.25,
                       help="same threshold for both models, always")
        q.add_argument("--imgsz", type=int, default=640)
        q.add_argument("--iou", type=float, default=0.5)
        q.add_argument("--loader", choices=["rtdetr", "yolo"], default="rtdetr",
                       help="rtdetr for RT-DETR checkpoints; yolo only for "
                            "genuine YOLO weights")
        q.add_argument("--device", default="",
                       help="e.g. 0 or cpu; empty lets ultralytics choose")

    r = sub.add_parser("rank")
    common(r)
    r.add_argument("--out", default="ranking.csv")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--min-gt", type=int, default=8)
    r.add_argument("--max-gt", type=int, default=90,
                   help="above this a scene is unreadable at column width")
    r.add_argument("--class-agnostic", action="store_true")
    r.add_argument("--window-frac", type=float, default=0.34,
                   help="match the --crop-frac you intend to render with")
    r.set_defaults(func=cmd_rank)

    d = sub.add_parser("render")
    common(d)
    d.add_argument("--names", nargs="+", required=True)
    d.add_argument("--out", default="fig4.png")
    d.add_argument("--crop", choices=["none", "auto", "contrast"],
                   default="none",
                   help="contrast: frame the window where A misses most and "
                        "B misses least")
    d.add_argument("--crop-frac", type=float, default=0.5)
    d.add_argument("--thickness", type=int, default=2)
    d.add_argument("--hide-fp", action="store_true",
                   help="draw only detections that hit a GT box, so the eye "
                        "compares green against red instead of wading through "
                        "low-score clutter")
    d.add_argument("--show-fn", action="store_true",
                   help="dashed red box on every GT instance this side misses")
    d.add_argument("--color-by-class", action="store_true",
                   help="colour detections by class instead of TP/FP")
    d.add_argument("--title-a", default="IAB+DRP")
    d.add_argument("--title-b", default="ADR-DETR")
    d.add_argument("--width", type=float, default=3.4, help="inches, one column")
    d.add_argument("--dpi", type=int, default=400)
    d.add_argument("--debug-titles", action="store_true")
    d.set_defaults(func=cmd_render)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()