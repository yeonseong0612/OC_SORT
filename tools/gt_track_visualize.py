"""
[SMOT4SB] Qualitative association check (CLAUDE.md Sec. 6.1).

Feeds GT boxes to OCSort as if they were detections (score=1.0), so tracking
failures can only come from our association changes, not detector error. This
computes NO quantitative metric (no SO-HOTA/HOTA) -- it only renders overlay
video(s) and a plain-text ID log for eyeballing, plus a per-run summary table.

--- Data caveat (repo `data/` as of this writing) ---
`data/` is a flat directory mixing two file-naming schemes. Only the
"<seq>_raw_<6-digit frame>.jpg/.txt" scheme forms genuine contiguous-frame
video sequences (~31 short sequences, 18-22 frames each); this script only
considers those. Labels are YOLO-format txt (`class cx cy w h`, normalized,
one line per bird, single class), NOT COCO JSON, and carry NO ground-truth
track/instance ID. Because of that, there is no real GT id to compare against
a tracker id -- the "GT id <-> tracker id" log CLAUDE.md Sec. 6.1 asks for is
therefore approximated as "GT detection index + centroid -> tracker output
id" per frame. This index is NOT a stable identity across frames (YOLO label
line order is not guaranteed constant), so it is only a rough eyeballing aid.
The overlay video (same color = same tracker ID across frames) is the primary
signal; use it to check: (1) same bird keeps the same ID/color across frames,
(2) IDs rarely change on an already-tracked bird, (3) short occlusion/overlap
gaps do not break a track.

Usage examples (run these yourself -- this script is not executed by Claude Code):

  # Single sequence, original OC-SORT similarity (IoU) -- unchanged since the
  # first version of this script (backward compatible).
  python tools/gt_track_visualize.py --seq 2026-03-18-10-59-19.004 \
      --asso-func iou --out /tmp/gt_iou.mp4

  # Single sequence, SMOT4SB-modified similarity (expanded_diou)
  python tools/gt_track_visualize.py --seq 2026-03-18-10-59-19.004 \
      --asso-func expanded_diou --out /tmp/gt_expanded_diou.mp4

  # Single sequence, BOTH similarities side by side (2 videos, one dir)
  python tools/gt_track_visualize.py --seq 2026-03-18-10-59-19.004 \
      --asso-func both --out-dir /tmp/gt_track_out

  # Batch: every "_raw_" sequence (31), expanded_diou only (default asso-func)
  python tools/gt_track_visualize.py --out-dir /tmp/gt_track_out

  # Batch: every sequence, both similarities (62 videos total)
  python tools/gt_track_visualize.py --seq all --asso-func both \
      --out-dir /tmp/gt_track_out --log-file /tmp/gt_track_out/log.txt

What to look for (no metrics -- eyeball the video / log):
  - Same bird = same ID (same overlay color) across frames.
  - Few/no ID switches on a continuously-visible bird.
  - A short gap in GT overlap (small birds often don't overlap frame-to-frame)
    should NOT break the track into a new ID under expanded_diou, whereas the
    plain --asso-func iou run is more likely to lose it.
  - The summary table's "tracks" column is a rough proxy: for the same
    sequence, expanded_diou creating noticeably fewer tracks than iou usually
    means fewer spurious ID switches (one real bird -> fewer distinct tracks).
"""
import argparse
import os
import re
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from trackers.ocsort_tracker.ocsort import OCSort, KalmanBoxTracker  # noqa: E402

RAW_SEQ_RE = re.compile(r"^(?P<seq>.+)_raw_(?P<frame>\d{6})\.jpg$")


def discover_raw_sequences(data_dir):
    """Group '<seq>_raw_<frame>.jpg' files into {seq_name: sorted frame ids}."""
    sequences = defaultdict(list)
    for fname in os.listdir(data_dir):
        m = RAW_SEQ_RE.match(fname)
        if m:
            sequences[m.group("seq")].append(int(m.group("frame")))
    for seq in sequences:
        sequences[seq].sort()
    return sequences


def load_yolo_labels(txt_path, img_w, img_h):
    """YOLO txt ('class cx cy w h', normalized) -> [[x1,y1,x2,y2,1.0], ...]."""
    dets = []
    if os.path.exists(txt_path):
        with open(txt_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cx, cy, w, h = (float(v) for v in parts[1:5])
                x1 = (cx - w / 2.0) * img_w
                y1 = (cy - h / 2.0) * img_h
                x2 = (cx + w / 2.0) * img_w
                y2 = (cy + h / 2.0) * img_h
                dets.append([x1, y1, x2, y2, 1.0])
    if dets:
        return np.array(dets, dtype=np.float64)
    return np.empty((0, 5), dtype=np.float64)


def id_to_color(track_id):
    """Deterministic, distinct-ish BGR color per tracker id (no palette cap)."""
    rng = np.random.RandomState((int(track_id) * 999331) % (2 ** 31))
    return tuple(int(c) for c in rng.randint(64, 255, size=3))


# [SMOT4SB] Fixed, non-ID style for GT boxes so they read as "ground truth"
# rather than another tracked box (Sec. 6.1 overlay request: thin/dashed/white,
# clearly distinct from the thick solid colored+labeled tracker boxes below).
GT_COLOR = (255, 255, 255)
GT_THICKNESS = 1
GT_DASH_LEN = 6
GT_GAP_LEN = 4


def draw_dashed_line(img, pt1, pt2, color, thickness=1, dash_len=6, gap_len=4):
    """Approximates a dashed line since cv2 has no native dashed-line primitive."""
    x1, y1 = pt1
    x2, y2 = pt2
    dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    if dist < 1e-6:
        return
    step = dash_len + gap_len
    n = int(dist / step) + 1
    for i in range(n):
        s = min(i * step / dist, 1.0)
        e = min((i * step + dash_len) / dist, 1.0)
        sx, sy = int(x1 + (x2 - x1) * s), int(y1 + (y2 - y1) * s)
        ex, ey = int(x1 + (x2 - x1) * e), int(y1 + (y2 - y1) * e)
        cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)


def draw_dashed_rect(img, pt1, pt2, color, thickness=1, dash_len=6, gap_len=4):
    x1, y1 = pt1
    x2, y2 = pt2
    draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_len, gap_len)
    draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_len, gap_len)
    draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash_len, gap_len)
    draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash_len, gap_len)


def draw_legend(img):
    """Top-left legend so GT vs. tracker style isn't left to guesswork."""
    text = "GT (white, dashed)  /  Track (colored, solid)"
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
    pad = 4
    cv2.rectangle(img, (2, 2), (2 + tw + 2 * pad, 2 + th + baseline + 2 * pad),
        (0, 0, 0), -1)
    cv2.putText(img, text, (2 + pad, 2 + pad + th), font, scale, (255, 255, 255),
        thick, cv2.LINE_AA)


def build_tracker(args, asso_func_name):
    ema_alpha = None if args.no_ema else args.ema_alpha
    return OCSort(
        det_thresh=args.det_thresh,
        iou_threshold=args.iou_threshold,
        asso_func=asso_func_name,
        use_byte=not args.no_byte,
        ema_alpha=ema_alpha,
    )


def run_sequence(seq_name, frame_ids, asso_func_name, args, data_dir, out_path, log):
    """Runs one (sequence, asso_func) combo end to end; returns a summary dict."""
    log(f"===== SEQUENCE: {seq_name} (asso_func={asso_func_name}, "
        f"frames={len(frame_ids)}) -> {out_path} =====")

    tracker = build_tracker(args, asso_func_name)
    writer = None
    total_frames = 0
    frames_with_gt = 0
    gt_count_sum = 0

    for frame_id in frame_ids:
        stem = f"{seq_name}_raw_{frame_id:06d}"
        img_path = data_dir / f"{stem}.jpg"
        txt_path = data_dir / f"{stem}.txt"

        frame = cv2.imread(str(img_path))
        if frame is None:
            log(f"[WARN] failed to read {img_path}, skipping")
            continue
        h, w = frame.shape[:2]
        dets = load_yolo_labels(txt_path, w, h)

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (w, h))

        # [SMOT4SB] img_info == img_size == this frame's real (h, w) keeps
        # OCSort.update's internal scale factor at 1.0, so GT boxes pass
        # through unmodified.
        online = tracker.update(dets, [h, w], [h, w])

        total_frames += 1
        frames_with_gt += 1 if len(dets) > 0 else 0
        gt_count_sum += len(dets)

        # No GT track id exists in this dataset (see module docstring) -- log
        # detection index + centroid as a rough stand-in for eyeballing only.
        gt_desc = [f"#{i}:({(d[0]+d[2])/2:.0f},{(d[1]+d[3])/2:.0f})"
                   for i, d in enumerate(dets)]
        trk_desc = [f"id{int(t[4])}:({(t[0]+t[2])/2:.0f},{(t[1]+t[3])/2:.0f})"
                    for t in online]
        log(f"[{seq_name}/{asso_func_name}] frame {frame_id:06d} | "
            f"GT[{len(dets)}] {gt_desc} | TRACK[{len(online)}] {trk_desc}")

        vis = frame.copy()
        # [SMOT4SB] GT drawn first (thin dashed white, no id label) so the
        # thicker solid colored+labeled tracker boxes drawn after it are never
        # occluded when the two overlap (Sec. 6.1 overlay request).
        if not args.no_draw_gt:
            for d in dets:
                draw_dashed_rect(vis, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])),
                    GT_COLOR, GT_THICKNESS, GT_DASH_LEN, GT_GAP_LEN)
        for t in online:
            x1, y1, x2, y2, tid = t
            color = id_to_color(int(tid))
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(vis, f"ID {int(tid)}", (int(x1), max(int(y1) - 6, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        draw_legend(vis)

        writer.write(vis)

    if writer is not None:
        writer.release()
        log(f"Saved video to {out_path}")
    else:
        log(f"[WARN] no frames were written for {seq_name}/{asso_func_name}")

    return {
        "seq": seq_name,
        "asso_func": asso_func_name,
        "total_frames": total_frames,
        "frames_with_gt": frames_with_gt,
        # [SMOT4SB] KalmanBoxTracker.count is reset to 0 in every OCSort.__init__
        # and only increments thereafter, so right after a combo finishes (and
        # before the next OCSort() is built) it equals that combo's total track
        # count -- including tracks that never survived long enough to appear
        # in `online` output (e.g. min_hits gating).
        "total_tracks": KalmanBoxTracker.count,
        "avg_gt_per_frame": (gt_count_sum / total_frames) if total_frames else 0.0,
    }


def print_summary_table(summary, log):
    log("")
    log("===== SUMMARY =====")
    header = (f'{"seq":40s} {"asso_func":14s} {"frames":>7s} '
              f'{"gt_frames":>10s} {"tracks":>7s} {"avg_gt/frame":>13s}')
    log(header)
    log("-" * len(header))
    for s in summary:
        log(f'{s["seq"]:40s} {s["asso_func"]:14s} {s["total_frames"]:7d} '
            f'{s["frames_with_gt"]:10d} {s["total_tracks"]:7d} '
            f'{s["avg_gt_per_frame"]:13.2f}')


def parse_args():
    p = argparse.ArgumentParser(
        description="[SMOT4SB] GT-box qualitative association check (no metrics).")
    p.add_argument("--data-dir", default="data",
        help="Root containing '<seq>_raw_<frame>.jpg/.txt' files (default: data)")
    p.add_argument("--seq", default=None,
        help="Sequence name (the part before '_raw_'). Omit, or pass 'all', to "
             "batch over every '_raw_' sequence found under --data-dir.")
    p.add_argument("--asso-func", choices=["iou", "expanded_diou", "both"],
        default="expanded_diou",
        help="Similarity function: original IoU vs. SMOT4SB expanded_diou "
             "(Eq. 3.2), or 'both' to run each sequence with both for side-by-"
             "side comparison.")
    p.add_argument("--out", default=None,
        help="Output video path. Only valid for a single (seq, asso-func) run; "
             "for batches (multiple sequences and/or --asso-func both) use "
             "--out-dir instead, which names files '<seq>_<asso_func>.mp4'.")
    p.add_argument("--out-dir", default="gt_track_out",
        help="Output directory for batch runs (default: gt_track_out)")
    p.add_argument("--fps", type=float, default=10.0, help="Output video frame rate")
    p.add_argument("--no-ema", action="store_true",
        help="Disable EMA velocity smoothing (Eq. 3.1); falls back to legacy per-update recompute")
    p.add_argument("--ema-alpha", type=float, default=0.8, help="EMA alpha when EMA is enabled")
    p.add_argument("--no-byte", action="store_true",
        help="Disable the ByteTrack low-score 2nd-round association")
    p.add_argument("--iou-threshold", type=float, default=0.25)
    p.add_argument("--det-thresh", type=float, default=0.25)
    p.add_argument("--no-draw-gt", action="store_true",
        help="Don't overlay raw GT boxes (thin dashed white, no id label) "
             "alongside the tracker output (thick solid, colored, id-labeled)")
    p.add_argument("--log-file", default=None,
        help="Also write the per-frame ID log (all sequences, with per-sequence "
             "headers) to this file, in addition to stdout")
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)

    sequences = discover_raw_sequences(data_dir)
    if not sequences:
        raise SystemExit(
            f"No '<seq>_raw_<frame>.jpg' sequences found under {data_dir}. "
            "This script only supports the contiguous-frame naming scheme "
            "(see the data caveat in this file's docstring).")

    is_batch_seq = args.seq is None or args.seq == "all"
    if is_batch_seq:
        seq_list = sorted(sequences.keys())
    else:
        if args.seq not in sequences:
            raise SystemExit(
                f"Sequence {args.seq!r} not found under {data_dir}. Available: "
                f"{sorted(sequences.keys())}")
        seq_list = [args.seq]

    asso_funcs_to_run = ["iou", "expanded_diou"] if args.asso_func == "both" \
        else [args.asso_func]

    combos = list(product(seq_list, asso_funcs_to_run))

    if args.out is not None and len(combos) != 1:
        raise SystemExit(
            "--out only supports a single (seq, asso-func) run "
            f"(got {len(combos)} combos: seq={seq_list}, asso_func={asso_funcs_to_run}). "
            "Use --out-dir for multiple sequences and/or --asso-func both.")

    out_dir = Path(args.out_dir)
    if args.out is None:
        out_dir.mkdir(parents=True, exist_ok=True)

    log_fh = open(args.log_file, "w") if args.log_file else None

    def log(msg):
        print(msg)
        if log_fh:
            log_fh.write(msg + "\n")
            log_fh.flush()

    log(f"[SMOT4SB] {len(combos)} run(s) -- sequences={seq_list if not is_batch_seq else f'ALL({len(seq_list)})'}, "
        f"asso_func={asso_funcs_to_run}, ema={'off' if args.no_ema else args.ema_alpha}, "
        f"byte={not args.no_byte}, iou_threshold={args.iou_threshold}, det_thresh={args.det_thresh}")

    summary = []
    for seq_name, asso_func_name in combos:
        frame_ids = sequences[seq_name]
        out_path = Path(args.out) if args.out is not None \
            else out_dir / f"{seq_name}_{asso_func_name}.mp4"
        stats = run_sequence(seq_name, frame_ids, asso_func_name, args, data_dir, out_path, log)
        summary.append(stats)

    print_summary_table(summary, log)

    if log_fh:
        log_fh.close()


if __name__ == "__main__":
    main()
