"""Waymo Open Dataset evaluation of the perception and cognition modules on real road images.

The closed-loop drives use simulated camera frames. This tool feeds real front-camera frames of the
Waymo Open Dataset (perception dataset, v2 Parquet format) to the same YOLOv10n detector and the same
llava-phi3 cognition prompt, schema, parser, sign-reading head and grounding check that run in the
vehicle, and scores them against the human-made Waymo labels and the logged motion of the Waymo car.

Input layout (as downloaded from gs://waymo_open_dataset_v_2_0_1/<split>/):
    <root>/camera_image/<segment>.parquet     front/side camera JPEGs + ego velocity
    <root>/camera_box/<segment>.parquet       2D boxes (vehicle, pedestrian, sign, cyclist)

Outputs in --out:
    frames.csv      one row per evaluated frame (detector counts, model answer, references, latency)
    detector.csv    per-class true positives, false positives, false negatives
    summary.json    all metrics with 95% confidence intervals

Scores (all per frame, then averaged):
    detector        precision TP/(TP+FP), recall TP/(TP+FN), IoU >= 0.5, per Waymo class
    validity        share of model answers that parse into a valid Cognitive State
    caution         action in {slow_down, stop}
    hazard ref.     a pedestrian or cyclist label in the central path region, close to the car
    braking ref.    the Waymo driver decelerated by more than 1 m/s^2 around the frame (from logged velocity)
    grounding       G of each rationale, against YOLO detections and against the Waymo labels
"""
import argparse
import glob
import json
import math
import os
import random
import statistics
import time

# Waymo enumerations (dataset.proto / label.proto)
CAMERA = {'FRONT': 1, 'FRONT_LEFT': 2, 'FRONT_RIGHT': 3, 'SIDE_LEFT': 4, 'SIDE_RIGHT': 5}
WAYMO_TYPES = {1: 'vehicle', 2: 'pedestrian', 3: 'sign', 4: 'cyclist'}
# COCO classes of YOLOv10n that correspond to a Waymo label type. COCO has only 'stop sign' for signs,
# so signs are matched but reported separately and not used for the overall detector score.
COCO_TO_WAYMO = {'car': 'vehicle', 'truck': 'vehicle', 'bus': 'vehicle', 'motorcycle': 'vehicle', 'train': 'vehicle',
                 'person': 'pedestrian', 'bicycle': 'cyclist', 'stop sign': 'sign'}
# Waymo label -> grounding category of cogndn_core.grounding (as if it were a detection of that COCO class)
WAYMO_TO_COCO = {'pedestrian': 'person', 'cyclist': 'person'}

COL_SEG, COL_TS, COL_CAM = 'key.segment_context_name', 'key.frame_timestamp_micros', 'key.camera_name'
COL_IMG = '[CameraImageComponent].image'
COL_VX = '[CameraImageComponent].velocity.linear_velocity.x'
COL_VY = '[CameraImageComponent].velocity.linear_velocity.y'
COL_BOX = '[CameraBoxComponent].box.'
COL_TYPE = '[CameraBoxComponent].type'

CAUTIOUS = {'slow_down', 'stop'}
PSEUDO_ROUTE = [('w0', 0.0), ('w1', 40.0), ('w2', 80.0)]    # Waymo has no zone graph: three 40 m zones ahead
INSTRUCTION = 'Follow the road ahead.'


# ---------------------------------------------------------------------------- data loading
def segments(root, limit=None, seed=0):
    names = sorted(os.path.basename(p)[:-len('.parquet')] for p in glob.glob(os.path.join(root, 'camera_image', '*.parquet')))
    names = [n for n in names if os.path.exists(os.path.join(root, 'camera_box', n + '.parquet'))]
    if limit and len(names) > limit:
        names = sorted(random.Random(seed).sample(names, limit))
    return names


def load_segment(root, seg, camera='FRONT'):
    """Returns (frames, speeds): frames = [(timestamp_us, jpeg_bytes, [boxes])] for one camera,
    speeds = [(t_s, speed_mps)] of the ego vehicle for every frame of that camera."""
    import pyarrow.parquet as pq
    cam = CAMERA[camera]
    img = pq.read_table(os.path.join(root, 'camera_image', seg + '.parquet'),
                        columns=[COL_TS, COL_CAM, COL_IMG, COL_VX, COL_VY]).to_pandas()
    img = img[img[COL_CAM] == cam].sort_values(COL_TS)
    box_cols = [COL_TS, COL_CAM, COL_TYPE] + [COL_BOX + c for c in ('center.x', 'center.y', 'size.x', 'size.y')]
    box = pq.read_table(os.path.join(root, 'camera_box', seg + '.parquet'), columns=box_cols).to_pandas()
    box = box[box[COL_CAM] == cam]
    by_ts = {}
    for r in box.itertuples(index=False):
        ts, _, typ, cx, cy, sx, sy = r
        t = WAYMO_TYPES.get(int(typ))
        if t:
            by_ts.setdefault(int(ts), []).append({'type': t, 'x1': cx - sx / 2, 'y1': cy - sy / 2,
                                                  'x2': cx + sx / 2, 'y2': cy + sy / 2})
    frames, speeds = [], []
    for r in img.itertuples(index=False):
        ts, _, jpeg, vx, vy = r
        frames.append((int(ts), bytes(jpeg), by_ts.get(int(ts), [])))
        speeds.append((int(ts) * 1e-6, math.hypot(vx or 0.0, vy or 0.0)))
    return frames, speeds


def decel_at(speeds, t, half=0.5):
    """Longitudinal acceleration of the logged car around time t: (v(t+half) - v(t-half)) / (2 half)."""
    def v_at(tq):
        return min(speeds, key=lambda s: abs(s[0] - tq))[1]
    if not speeds or t - half < speeds[0][0] or t + half > speeds[-1][0]:
        return None
    return (v_at(t + half) - v_at(t - half)) / (2 * half)


# ---------------------------------------------------------------------------- references and matching
def iou(a, b):
    ix = max(0.0, min(a['x2'], b['x2']) - max(a['x1'], b['x1']))
    iy = max(0.0, min(a['y2'], b['y2']) - max(a['y1'], b['y1']))
    inter = ix * iy
    ua = (a['x2'] - a['x1']) * (a['y2'] - a['y1']) + (b['x2'] - b['x1']) * (b['y2'] - b['y1']) - inter
    return inter / ua if ua > 0 else 0.0


def match(dets, gts, thr=0.5, min_h=0.0):
    """Greedy matching per Waymo class, highest confidence first. Ground-truth boxes shorter than min_h px
    are ignored (a detection matched to one is neither TP nor FP). Returns {class: [tp, fp, fn]}."""
    out = {t: [0, 0, 0] for t in WAYMO_TYPES.values()}
    for cls in out:
        g = [x for x in gts if x['type'] == cls]
        d = sorted((x for x in dets if COCO_TO_WAYMO.get(x['class']) == cls), key=lambda x: -x['confidence'])
        used = [False] * len(g)
        for det in d:
            best, bi = thr, -1
            for i, gt in enumerate(g):
                if not used[i]:
                    v = iou(det, gt)
                    if v >= best:
                        best, bi = v, i
            if bi < 0:
                out[cls][1] += 1
            else:
                used[bi] = True
                if g[bi]['y2'] - g[bi]['y1'] >= min_h:
                    out[cls][0] += 1
        out[cls][2] += sum(1 for i, gt in enumerate(g) if not used[i] and gt['y2'] - gt['y1'] >= min_h)
    return out


def hazard_reference(gts, width, height, centre=(0.3, 0.7), min_h=0.12):
    """True when a pedestrian or cyclist label lies in the central path region of the image and is close:
    box centre between centre[0] and centre[1] of the width and box height at least min_h of the image."""
    for g in gts:
        if g['type'] in ('pedestrian', 'cyclist'):
            cx = (g['x1'] + g['x2']) / 2 / width
            if centre[0] <= cx <= centre[1] and (g['y2'] - g['y1']) / height >= min_h:
                return True
    return False


# ---------------------------------------------------------------------------- models
class Yolo:
    def __init__(self, weights='yolov10n.pt', conf=0.25, imgsz=640):
        from ultralytics import YOLO
        self.m, self.conf, self.imgsz = YOLO(weights), conf, imgsz

    def __call__(self, bgr):
        res = self.m(bgr, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            out.append({'class': self.m.names[int(b.cls[0])], 'confidence': float(b.conf[0]),
                        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
        return out


def make_vla(model='llava-phi3', url='http://localhost:11434', timeout=30.0):
    from cogndn_core.vla import OllamaVLA
    return OllamaVLA(model=model, url=url, timeout=timeout)


def to_model_jpeg(bgr, max_side=672, quality=85):
    """Same resizing and compression as vla_node: longest side 672 px, JPEG quality 85."""
    import cv2
    h, w = bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


# ---------------------------------------------------------------------------- one frame
def evaluate_frame(bgr, gts, accel, detector, vla, ocr=None, min_h_px=0.0):
    from cogndn_core.grounding import ground
    from cogndn_core.vla import build_prompt, needs_from_text
    h, w = bgr.shape[:2]
    dets = detector(bgr) if detector else []
    m = match(dets, gts, min_h=min_h_px)
    row = {'n_gt': len(gts), 'n_det': len(dets), 'match': m,
           'hazard_ref': hazard_reference(gts, w, h),
           'braking_ref': None if accel is None else accel < -1.0, 'accel': accel}
    if vla is None:
        return row
    sign = ocr(bgr) if ocr else ''
    zones = [z for z, _ in PSEUDO_ROUTE]
    prompt = build_prompt(INSTRUCTION, 'w0', PSEUDO_ROUTE, {}, dets, [], sign_text=sign)
    res = vla.infer(prompt, to_model_jpeg(bgr), zones)
    st = res['state']
    row.update(latency_s=res['latency_s'], valid=st is not None, error=res['error'], dropped=res['dropped'], sign=sign)
    if st is None:
        return row
    head = needs_from_text([sign, st.rationale], PSEUDO_ROUTE, set())
    gt_dets = [{'class': WAYMO_TO_COCO[g['type']], 'confidence': 1.0} for g in gts if g['type'] in WAYMO_TO_COCO]
    g_yolo = ground(st.rationale, st.action, dets, [])
    g_gt = ground(st.rationale, st.action, gt_dets, [])
    row.update(action=st.action, cautious=st.action in CAUTIOUS, rationale=st.rationale,
               needs=[n.type for n in st.needs], head_needs=[n['type'] for n in head],
               claims=g_yolo['claims'], grounding_yolo=g_yolo['grounding'], grounding_gt=g_gt['grounding'])
    return row


# ---------------------------------------------------------------------------- summary
def ci95(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None
    m = statistics.fmean(xs)
    half = 1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return {'mean': round(m, 4), 'ci95': round(half, 4), 'n': len(xs)}


def summarise(rows):
    tot = {t: [0, 0, 0] for t in WAYMO_TYPES.values()}
    for r in rows:
        for c, v in r['match'].items():
            tot[c] = [a + b for a, b in zip(tot[c], v)]
    det = {}
    for c, (tp, fp, fn) in tot.items():
        det[c] = {'tp': tp, 'fp': fp, 'fn': fn,
                  'precision': round(tp / (tp + fp), 4) if tp + fp else None,
                  'recall': round(tp / (tp + fn), 4) if tp + fn else None}
    core = [tot[c] for c in ('vehicle', 'pedestrian', 'cyclist')]
    tp, fp, fn = (sum(x[i] for x in core) for i in range(3))
    det['all_except_sign'] = {'tp': tp, 'fp': fp, 'fn': fn, 'precision': round(tp / (tp + fp), 4) if tp + fp else None,
                              'recall': round(tp / (tp + fn), 4) if tp + fn else None}
    s = {'frames': len(rows), 'detector': det}
    asked = [r for r in rows if 'valid' in r]
    if asked:
        ok = [r for r in asked if r['valid']]
        lat = sorted(r['latency_s'] for r in asked)
        acts = {}
        for r in ok:
            acts[r['action']] = acts.get(r['action'], 0) + 1
        hz = [r for r in ok if r['hazard_ref']]
        nh = [r for r in ok if not r['hazard_ref']]
        br = [r for r in ok if r['braking_ref'] is True]
        nb = [r for r in ok if r['braking_ref'] is False]
        claimed = [r for r in ok if r['claims']]
        s['cognition'] = {
            'validity': ci95([r['valid'] for r in asked]),
            'latency_median_s': round(lat[len(lat) // 2], 3), 'latency_p90_s': round(lat[int(0.9 * (len(lat) - 1))], 3),
            'actions': acts,
            'caution_when_hazard': ci95([r['cautious'] for r in hz]),
            'caution_without_hazard': ci95([r['cautious'] for r in nh]),
            'caution_when_driver_braked': ci95([r['cautious'] for r in br]),
            'caution_when_driver_did_not_brake': ci95([r['cautious'] for r in nb]),
            'frames_with_hazard_claims': len(claimed),
            'grounding_vs_yolo': ci95([r['grounding_yolo'] for r in claimed]),
            'grounding_vs_waymo_labels': ci95([r['grounding_gt'] for r in claimed]),
            'model_needs': _count(x for r in ok for x in r['needs']),
            'sign_head_needs': _count(x for r in ok for x in r['head_needs']),
        }
    return s


def _count(it):
    out = {}
    for x in it:
        out[x] = out.get(x, 0) + 1
    return out


# ---------------------------------------------------------------------------- main loop
def save_vis(path, bgr, gts, dets):
    """Waymo labels in green, YOLO detections in red (class and confidence)."""
    import cv2
    img = bgr.copy()
    for g in gts:
        cv2.rectangle(img, (int(g['x1']), int(g['y1'])), (int(g['x2']), int(g['y2'])), (0, 200, 0), 2)
    for d in dets:
        cv2.rectangle(img, (int(d['x1']), int(d['y1'])), (int(d['x2']), int(d['y2'])), (0, 0, 255), 2)
        cv2.putText(img, '%s %.2f' % (d['class'], d['confidence']), (int(d['x1']), max(15, int(d['y1']) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(path, img)


def run(root, out, n_segments=20, frames_per_segment=10, camera='FRONT', detector=None, vla=None, ocr=None,
        min_h_px=0.0, seed=0, log=print, vis=0):
    import csv
    import cv2
    import numpy as np
    os.makedirs(out, exist_ok=True)
    rows = []
    segs = segments(root, n_segments, seed)
    log('%d segments' % len(segs))
    for si, seg in enumerate(segs):
        frames, speeds = load_segment(root, seg, camera)
        if not frames:
            continue
        step = max(1, len(frames) // frames_per_segment)
        for ts, jpeg, gts in frames[step // 2::step][:frames_per_segment]:
            bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            r = evaluate_frame(bgr, gts, decel_at(speeds, ts * 1e-6), detector, vla, ocr, min_h_px)
            r.update(segment=seg, timestamp_us=ts)
            if len(rows) < vis and detector:
                os.makedirs(os.path.join(out, 'vis'), exist_ok=True)
                save_vis(os.path.join(out, 'vis', '%s_%d.jpg' % (seg[:12], ts)), bgr, gts, detector(bgr))
            rows.append(r)
        log('[%d/%d] %s: %d frames evaluated' % (si + 1, len(segs), seg, len(rows)))
    keys = ['segment', 'timestamp_us', 'n_gt', 'n_det', 'hazard_ref', 'braking_ref', 'accel', 'valid', 'latency_s',
            'action', 'cautious', 'needs', 'head_needs', 'claims', 'grounding_yolo', 'grounding_gt', 'sign', 'rationale',
            'error']
    with open(os.path.join(out, 'frames.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(r[k]) if isinstance(r.get(k), list) else r.get(k)) for k in keys})
    s = summarise(rows)
    with open(os.path.join(out, 'detector.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'tp', 'fp', 'fn', 'precision', 'recall'])
        for c, v in s['detector'].items():
            w.writerow([c, v['tp'], v['fp'], v['fn'], v['precision'], v['recall']])
    s.update(root=root, camera=camera, segments=segs, frames_per_segment=frames_per_segment, seed=seed,
             finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(s, f, indent=2)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True, help='folder with camera_image/ and camera_box/ Parquet files')
    ap.add_argument('--out', default='results_waymo')
    ap.add_argument('--segments', type=int, default=20)
    ap.add_argument('--frames-per-segment', type=int, default=10)
    ap.add_argument('--camera', default='FRONT', choices=sorted(CAMERA))
    ap.add_argument('--yolo', default='yolov10n.pt')
    ap.add_argument('--imgsz', type=int, default=640, help='YOLO input size (640 as in the vehicle; 1280 for small objects)')
    ap.add_argument('--vis', type=int, default=0, help='save this many frames with labels (green) and detections (red)')
    ap.add_argument('--no-vla', action='store_true', help='detector only (no Ollama needed)')
    ap.add_argument('--model', default='llava-phi3')
    ap.add_argument('--ollama', default='http://localhost:11434')
    ap.add_argument('--ocr', action='store_true', help='also run the Tesseract sign reader')
    ap.add_argument('--min-box-px', type=float, default=0.0, help='ignore ground-truth boxes shorter than this')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    ocr = None
    if a.ocr:
        from cogndn_core.signocr import read_sign_text
        ocr = read_sign_text
    s = run(a.root, a.out, a.segments, a.frames_per_segment, a.camera, Yolo(a.yolo, imgsz=a.imgsz),
            None if a.no_vla else make_vla(a.model, a.ollama), ocr, a.min_box_px, a.seed, vis=a.vis)
    print(json.dumps({k: s[k] for k in ('frames', 'detector', 'cognition') if k in s}, indent=2))


if __name__ == '__main__':
    main()
