"""Tests of the Waymo evaluation pipeline on a small synthetic segment written in the Waymo v2 Parquet schema."""
import json
import os
import sys

HERE = os.path.dirname(__file__)
sys.path[:0] = [os.path.join(HERE, '..'), os.path.join(HERE, '..', '..', 'cogndn_core')]

import pytest  # noqa: E402

pa = pytest.importorskip('pyarrow')
cv2 = pytest.importorskip('cv2')
np = pytest.importorskip('numpy')
import pyarrow.parquet as pq  # noqa: E402

from cogndn_eval import waymo_eval as we  # noqa: E402

W, H = 960, 640


def _write_segment(root, seg='seg_a', n=20):
    os.makedirs(os.path.join(root, 'camera_image'), exist_ok=True)
    os.makedirs(os.path.join(root, 'camera_box'), exist_ok=True)
    img = np.full((H, W, 3), 120, np.uint8)
    jpeg = cv2.imencode('.jpg', img)[1].tobytes()
    ts = [1_000_000 + 100_000 * i for i in range(n)]               # 10 Hz, 2 s
    speed = [10.0 - (0.3 * (i - 10) if i >= 10 else 0.0) for i in range(n)]  # brakes at 3 m/s^2 after 1 s
    rows = {we.COL_SEG: [], we.COL_TS: [], we.COL_CAM: [], we.COL_IMG: [], we.COL_VX: [], we.COL_VY: []}
    for cam in (1, 2):
        for t, v in zip(ts, speed):
            for k, x in ((we.COL_SEG, seg), (we.COL_TS, t), (we.COL_CAM, cam), (we.COL_IMG, jpeg),
                         (we.COL_VX, v), (we.COL_VY, 0.0)):
                rows[k].append(x)
    pq.write_table(pa.table(rows), os.path.join(root, 'camera_image', seg + '.parquet'))
    b = {we.COL_SEG: [], we.COL_TS: [], we.COL_CAM: [], we.COL_TYPE: []}
    for c in ('center.x', 'center.y', 'size.x', 'size.y'):
        b[we.COL_BOX + c] = []
    for t in ts:
        # a close pedestrian in the centre and a car on the left, front camera only
        for typ, cx, cy, sx, sy in ((2, 480, 400, 60, 160), (1, 150, 380, 200, 120)):
            for k, x in ((we.COL_SEG, seg), (we.COL_TS, t), (we.COL_CAM, 1), (we.COL_TYPE, typ),
                         (we.COL_BOX + 'center.x', cx), (we.COL_BOX + 'center.y', cy),
                         (we.COL_BOX + 'size.x', sx), (we.COL_BOX + 'size.y', sy)):
                b[k].append(x)
    pq.write_table(pa.table(b), os.path.join(root, 'camera_box', seg + '.parquet'))
    return seg


class FakeDetector:
    """Finds the pedestrian exactly, misses the car and reports one false truck."""
    def __call__(self, bgr):
        return [{'class': 'person', 'confidence': 0.9, 'x1': 450, 'y1': 320, 'x2': 510, 'y2': 480},
                {'class': 'truck', 'confidence': 0.5, 'x1': 800, 'y1': 100, 'x2': 900, 'y2': 200}]


class FakeVLA:
    def __init__(self):
        self.prompts = []

    def infer(self, prompt, image_jpeg, zone_ids, type_names=None):
        self.prompts.append(prompt)
        raw = json.dumps({'action': 'slow_down', 'rationale': 'A pedestrian is crossing ahead.',
                          'needs': [{'type': 'crosswalk', 'zone': 'w1', 'confidence': 0.8}]})
        from cogndn_core.schema import parse_state
        st, dropped, err = parse_state(raw, set(zone_ids), {'hazard', 'crosswalk', 'signal', 'workzone', 'detour', 'scene'})
        return {'state': st, 'latency_s': 2.0, 'raw': raw, 'dropped': dropped, 'error': err}


def test_iou_and_matching():
    a = {'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10}
    assert we.iou(a, a) == pytest.approx(1.0)
    assert we.iou(a, {'x1': 5, 'y1': 0, 'x2': 15, 'y2': 10}) == pytest.approx(1 / 3)
    m = we.match([{'class': 'car', 'confidence': 0.9, **a}], [{'type': 'vehicle', **a}, {'type': 'pedestrian', **a}])
    assert m['vehicle'] == [1, 0, 0] and m['pedestrian'] == [0, 0, 1]


def test_hazard_reference():
    ped = {'type': 'pedestrian', 'x1': 450, 'y1': 320, 'x2': 510, 'y2': 480}
    assert we.hazard_reference([ped], W, H)
    assert not we.hazard_reference([dict(ped, x1=10, x2=70)], W, H)         # at the roadside
    assert not we.hazard_reference([dict(ped, y1=470)], W, H)               # far away (small)


def test_load_segment_and_braking(tmp_path):
    seg = _write_segment(str(tmp_path))
    frames, speeds = we.load_segment(str(tmp_path), seg)
    assert len(frames) == 20 and len(frames[0][2]) == 2                      # front camera only
    assert we.decel_at(speeds, 2.4) == pytest.approx(-3.0, abs=0.35)
    assert we.decel_at(speeds, 1.0) is None                                  # window outside the log


def test_run_end_to_end(tmp_path):
    root, out = str(tmp_path / 'wod'), str(tmp_path / 'out')
    _write_segment(root)
    vla = FakeVLA()
    s = we.run(root, out, n_segments=5, frames_per_segment=4, detector=FakeDetector(), vla=vla, log=lambda *_: None)
    assert s['frames'] == 4 and len(vla.prompts) == 4
    assert 'Detected objects: person 0.90, truck 0.50' in vla.prompts[0]
    d = s['detector']
    assert d['pedestrian']['recall'] == 1.0 and d['vehicle']['recall'] == 0.0 and d['vehicle']['fp'] == 4
    c = s['cognition']
    assert c['validity']['mean'] == 1.0 and c['caution_when_hazard']['mean'] == 1.0
    assert c['grounding_vs_yolo']['mean'] == 1.0 and c['grounding_vs_waymo_labels']['mean'] == 1.0
    assert c['model_needs'] == {'crosswalk': 4}
    for f in ('frames.csv', 'detector.csv', 'summary.json'):
        assert os.path.exists(os.path.join(out, f))
