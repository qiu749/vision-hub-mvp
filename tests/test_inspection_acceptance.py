"""Black-box regression cases for packaged LED inspection, independent of camera hardware."""
import tempfile
import unittest
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from core import pack_manager, vision_engine
from core.realtime_inspector import RealtimeInspectionSession


def clip(steps):
    blank = np.zeros_like(steps[0])
    frames = [blank] * 6
    for image in steps:
        frames.extend([image] * 8 + [blank] * 4)
    return np.stack(frames)


def sequence():
    lamps = []
    for x, y in [(62, 65), (97, 85), (133, 67), (165, 85), (200, 60)]:
        image = np.zeros((164, 320, 3), np.uint8)
        cv2.rectangle(image, (x, y), (x + 20, y + 24), (248, 210, 0), -1)
        lamps.append(image)
    return lamps


def round_trip(steps):
    full = np.maximum.reduce(steps)
    template = dict(
        steps=vision_engine.extract_stable_steps(clip(steps), 30),
        params=dict(lit_thresh=38, min_lit_px=12, is_nondark=False, fps=30),
        vfull=full, preview_bgr=full, cluster_mask=np.ones(full.shape[:2], np.uint8),
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'acceptance.zip'
        pack_manager.build_algorithm_pack_zip('ACCEPTANCE', 'v1', template, str(path))
        return pack_manager.load_algorithm_pack_zip(str(path))


def realtime(pack, frames):
    session = RealtimeInspectionSession(pack, 30)
    for frame in frames:
        if session.process_frame(frame)['auto_done']:
            break
    return session.finalize()


class PackagedInspection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lamps = sequence()
        cls.full = np.maximum.reduce(cls.lamps)
        cls.steps = [cls.full, *cls.lamps]
        cls.pack = round_trip(cls.steps)

    def test_truncated_cycle_after_automatic_dark_timeout(self):
        blank = np.zeros_like(self.full)
        session = RealtimeInspectionSession(self.pack, 30)
        for frame in clip(self.steps[:3]):
            session.process_frame(frame)
        for _ in range(90):
            if session.process_frame(blank)['auto_done']:
                break
        result = session.finalize()
        self.assertEqual(result['overall'], 'INCOMPLETE')
        self.assertEqual(result['checked_steps'], 3)

    def test_manual_stop_cannot_clear_or_promote_a_result(self):
        for seq, expected in [(self.steps, 'INCOMPLETE'), (self.steps + [self.steps[1]], 'NG')]:
            with self.subTest(expected=expected):
                session = RealtimeInspectionSession(self.pack, 30)
                for frame in clip(seq):
                    session.process_frame(frame)
                result = session.finalize(interrupted=True)
                plugin = dict(self.pack, plugin_ns={'post_filter_defects': lambda items, ctx: []})
                self.assertEqual(pack_manager.apply_defect_hook(plugin, result)['overall'], expected)

    def test_realtime_and_offline_on_same_inputs(self):
        for mode, seq in [('full-first', self.steps), ('sequential', self.lamps)]:
            pack = round_trip(seq)
            self.assertEqual(len(pack['steps']), len(seq))
            cases = {
                'complete': seq,
                'short': seq[:-1],
                'dark': [np.zeros_like(self.full)],
                'missing': seq[:2] + seq[3:],
                'swapped': seq[:2] + [seq[3], seq[2]] + seq[4:],
                'extra': seq + [seq[1]],
                'repeated': seq[:3] + [seq[1]] + seq[3:],
                'wrong_color': seq[:2] + [seq[2][:, :, ::-1]] + seq[3:],
                'stray_light': seq[:2] + [np.maximum(seq[2], seq[1])] + seq[3:],
            }
            for name, steps in cases.items():
                frames = clip(steps)
                for path, inspect in [
                    ('live', realtime),
                    ('replay', lambda p, f: pack_manager.run_pack_inspection(p, f, 30)),
                ]:
                    with self.subTest(mode=mode, case=name, path=path):
                        result = inspect(pack, frames)
                        expected = {'complete': 'PASS', 'short': 'INCOMPLETE', 'dark': 'INCOMPLETE'}.get(name, 'NG')
                        self.assertEqual(result['overall'], expected, result['defects'])
                        if name == 'complete':
                            self.assertEqual(result['checked_steps'], len(seq))
                        if name in ('short', 'dark'):
                            self.assertLess(result['checked_steps'], len(seq))


class StationAcceptance(unittest.TestCase):
    def test_independent_stations_and_retest(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, VISION_EDGE_CACHE_DIR=root):
            from edge import app as edge
            from edge.records import RecordStore
            lights = sequence()
            steps = [np.maximum.reduce(lights), *lights]
            stations = {sid: edge.StationState(sid, sid, '127.0.0.1') for sid in edge.STATION_IDS}
            pack = round_trip(steps)
            for station in stations.values():
                station.loaded_pack = pack
            with patch.multiple(edge, STATIONS=stations, CACHE_DIR=root, DESKTOP_DIR=root,
                                records=RecordStore(Path(root) / 'inspections.db')):
                self.run_cycles(edge, root, steps)

    def run_cycles(self, edge, root, steps):
        client = TestClient(edge.app)
        self.addCleanup(client.close)
        first, second = edge.STATION_IDS

        def inspect(sid, filename, frames):
            writer = cv2.VideoWriter(str(Path(root) / filename), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 164))
            self.assertTrue(writer.isOpened())
            for frame in clip(frames):
                writer.write(frame)
            writer.release()
            with client.websocket_connect('/ws/stream_video') as ws:
                ws.send_json(dict(station_id=sid, sn='A', filename=filename, source_type='desktop', speed=100))
                while True:
                    msg = ws.receive_json()
                    self.assertNotEqual(msg['type'], 'error', msg.get('msg'))
                    if msg['type'] == 'final':
                        return msg

        with ThreadPoolExecutor(max_workers=2) as pool:
            partial = pool.submit(inspect, first, 'partial.mp4', steps[:3])
            extra = pool.submit(inspect, second, 'extra.mp4', steps + [steps[1]])
            a, b = partial.result(), extra.result()
        c = inspect(first, 'complete.mp4', steps)
        self.assertEqual([r['overall'] for r in (a, b, c)], ['INCOMPLETE', 'NG', 'PASS'])
        self.assertEqual(a['checked_steps'], 3)
        self.assertEqual(len({r['local_id'] for r in (a, b, c)}), 3)
        self.assertEqual(client.get('/api/captured/inspections.db').status_code, 404)
        rows = client.get('/api/local_records', params={'station_id': first}).json()
        self.assertEqual([r['local_id'] for r in rows], [c['local_id'], a['local_id']])
        self.assertEqual(client.get(rows[0]['overview_url']).headers['content-type'], 'image/jpeg')
        self.assertFalse(any(r['hub_reported'] for r in rows))
        bad_request = dict(station_id=first, local_id=b['local_id'])
        self.assertEqual(client.post('/api/push_fp_video', json=bad_request).status_code, 400)


if __name__ == '__main__':
    unittest.main()
