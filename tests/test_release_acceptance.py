"""Exercise the public FastAPI routes against disposable SQLite data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
import requests

from core import pack_manager
from edge.records import RecordStore
from hub import db


class PublicationAcceptance(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        for sub in ('packs', 'videos', 'previews', 'results'):
            (root / sub).mkdir()
        storage = patch.multiple(db, DB_PATH=str(root / 'hub.db'), STORAGE_DIR=str(root))
        storage.start()
        self.addCleanup(storage.stop)
        from hub.app import app
        db.init_db()
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.conn = db.get_conn()
        self.addCleanup(self.conn.close)
        self.pid = self.conn.execute(
            """INSERT INTO packs (model_code, version, zip_path, status, created_at)
               VALUES ('QA', 'v1', ?, 'draft', ?)""",
            (str(root / 'packs' / 'sample.zip'), db.now_str()),
        ).lastrowid
        self.conn.commit()

    def test_result_retry_after_restart_and_lost_reply(self):
        path = Path(db.STORAGE_DIR) / 'edge.db'
        store = RecordStore(path)
        payload = dict(inspection_id='QA-01-0001', station_id='QA-01', sn='A',
                       captured_at='2025-07-01 02:03:04',
                       model_code='QA', pack_version='v1', overall='INCOMPLETE',
                       checked_steps=3, required_steps=6, ng_count=0, defects=[],
                       ecc=1.0, angle_deg=0.0, total_ms=500)
        store.save(dict(payload, local_id=payload['inspection_id']), payload)
        url = '/api/results/report'

        def lose_reply(endpoint, json, timeout):
            self.assertEqual(self.client.post(endpoint, json=json).status_code, 200)
            raise requests.Timeout('Lost response')

        with patch('edge.records.requests.post', side_effect=lose_reply):
            self.assertFalse(store.send_one(url))
        resumed = RecordStore(path)
        self.assertFalse(resumed.list()[0]['hub_reported'])
        with patch('edge.records.time.time', return_value=4_000_000_000), patch(
            'edge.records.requests.post', side_effect=lambda endpoint, json, timeout: self.client.post(endpoint, json=json)
        ):
            self.assertTrue(resumed.send_one(url))
            self.assertFalse(resumed.send_one(url))
        self.assertTrue(resumed.list()[0]['hub_reported'])
        totals = self.client.get('/api/dashboard').json()
        self.assertEqual([totals[k] for k in ('res_total', 'res_pass', 'res_ng', 'res_incomplete')], [1, 0, 0, 1])
        self.assertEqual(self.client.get('/api/results?overall=NG').json(), [])
        rows = self.client.get('/api/results?overall=INCOMPLETE').json()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['created_at'], payload['captured_at'])
        self.assertEqual(rows[0]['required_steps'], 6)
        self.assertEqual(self.client.post(url, json=dict(payload, sn='B')).status_code, 409)

    def test_misreported_pass_is_blocked(self):
        self.conn.execute('UPDATE packs SET step_count=6 WHERE id=?', (self.pid,))
        self.conn.commit()
        payload = dict(station_id='QA-02', sn='B', model_code='QA', pack_version='v1',
                       overall='PASS', checked_steps=3, required_steps=3, ng_count=0,
                       defects=[], ecc=1.0, angle_deg=0.0, total_ms=500)
        route = '/api/results/report'
        full = dict(payload, checked_steps=6, required_steps=6)
        self.assertEqual(self.client.post(route, json=full).status_code, 422)
        self.conn.execute("UPDATE packs SET status='published' WHERE id=?", (self.pid,))
        self.conn.commit()
        for invalid in [payload, dict(full, pack_version='unknown'), dict(full, ecc=0), dict(full, ng_count=1)]:
            with self.subTest(invalid=invalid):
                self.assertEqual(self.client.post(route, json=invalid).status_code, 422)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM results').fetchone()[0], 0)
        self.assertEqual(self.client.post(route, json=full).status_code, 200)

    def test_review_is_tied_to_the_original_inspection(self):
        result = dict(station_id='QA-02', sn='A', model_code='QA', pack_version='v1',
                      overall='NG', checked_steps=6, required_steps=6, ng_count=1,
                      defects=[{'step': 1, 'reason': '串亮'}], ecc=1.0, angle_deg=0.0, total_ms=500)
        first, second = [self.client.post('/api/results/report', json=dict(result, inspection_id=key))
                         .json()['result_id'] for key in ('first', 'second')]
        review = dict(station_id='QA-02', sn='A', model_code='QA', result_id=str(first))

        def submit(data):
            return self.client.post('/api/videos/push_fp', data=data, files={'file': ('test.mp4', b'sample')})

        with patch('hub.agent_runner.generate_proactive_fp_proposal'):
            self.assertEqual(submit(dict(review, station_id='QA-01')).status_code, 409)
            self.assertEqual(submit(dict(review, sn='B')).status_code, 409)
            video_id = submit(review).json()['video_id']
            self.assertEqual(submit(review).json()['video_id'], video_id)
        self.assertEqual(self.conn.execute('SELECT COUNT(*) FROM videos').fetchone()[0], 1)
        rows = self.conn.execute('SELECT id, fp_video_id FROM results').fetchall()
        self.assertEqual(dict(rows), {first: video_id, second: None})

    def test_draft_cannot_reach_station(self):
        r = self.client.post('/api/stations/QA-01/assign', json={'pack_id': self.pid})
        self.assertIn(r.status_code, (400, 403, 409, 422), r.text)
        self.assertIsNone(self.conn.execute('SELECT target_pack_id FROM stations WHERE target_pack_id IS NOT NULL').fetchone())

    def test_unrelated_ng_cannot_satisfy_guard(self):
        from hub.release_gate import detected
        result = dict(overall='NG', defects=[{'step': 3, 'reason': '串亮', 'kinds': ['extra_led']}])
        malicious = {'plugin_ns': {'post_filter_defects': lambda ds, ctx: [
            {'step': 2, 'reason': '死灯', 'kinds': ['dead_led']}
        ]}, 'manifest': {}}
        pack_manager.apply_defect_hook(malicious, result)
        self.assertTrue(detected(result, 'extra_led', 3))
        self.assertFalse(detected(result, 'extra_led', 2))
        self.assertFalse(detected(result, 'dead_led', 2))

    def test_no_direct_publish_without_validated_artifact(self):
        r = self.client.post(f'/api/packs/{self.pid}/publish')
        self.assertIn(r.status_code, (400, 403, 409, 422), r.text)
        self.assertEqual(self.conn.execute('SELECT status FROM packs').fetchone()[0], 'draft')

    def test_validate_publish_and_reject_stale_evidence(self):
        from hub import agent_runner
        black = np.zeros((164, 320, 3), np.uint8)
        lamps = []
        for x, y in [(62, 65), (97, 85), (133, 67), (165, 85), (200, 60)]:
            lamp = black.copy()
            cv2.rectangle(lamp, (x, y), (x + 20, y + 24), (248, 210, 0), -1)
            lamps.append(lamp)
        movie = Path(db.STORAGE_DIR) / 'sample.mp4'
        writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 164))
        self.assertTrue(writer.isOpened(), 'OpenCV needs mp4v video support for this test')
        for frame in [black] * 6:
            writer.write(frame)
        for step in [np.maximum.reduce(lamps), *lamps]:
            for frame in [step] * 8 + [black] * 4:
                writer.write(frame)
        writer.release()
        upload = self.client.post('/api/videos/upload', data={'model_code': 'LED'},
                                  files={'file': ('ok.mp4', movie.read_bytes())}).json()
        build = self.client.post('/api/packs/generate', json={'video_id': upload['video_id'], 'auto_publish': True})
        self.assertEqual(build.status_code, 200, build.text)
        pack_id = build.json()['pack_id']
        heartbeat = '/api/stations/heartbeat'
        self.assertEqual(self.client.post(heartbeat, json={'station_id': 'QA-01'}).json()['target_pack']['id'], pack_id)
        proposal = agent_runner.save_proposal('LED', pack_id, pack_manager.DEFAULT_PLUGIN_CODE, 'review', 'test')
        route = f"/api/proposals/{proposal['id']}"
        self.assertTrue(proposal['guard_passed'])
        sample = Path(upload['filepath'])
        sample.write_bytes(movie.read_bytes() + b'changed')
        self.assertIsNone(self.client.post(heartbeat, json={'station_id': 'QA-01'}).json()['target_pack'])
        self.assertFalse(self.client.get(route).json()['guard_passed'])
        self.assertEqual(self.client.post(route + '/approve', json={}).status_code, 400)
        sample.write_bytes(movie.read_bytes())
        approved = self.client.post(route + '/approve', json={'push_station_id': 'QA-01'})
        self.assertEqual(approved.status_code, 200, approved.text)
        self.assertEqual(self.client.get(route).json()['status'], 'approved')
        self.assertEqual(self.client.post(route + '/approve', json={}).status_code, 400)
        self.assertEqual(self.client.post(route + '/dismiss').status_code, 409)
        target = self.client.post(heartbeat, json={'station_id': 'QA-01'}).json()['target_pack']
        self.assertEqual(target['id'], approved.json()['published']['pack_id'])
        self.assertEqual(len(target['sha256']), 64)

    def test_invalid_reports_rejected_before_commit(self):
        self.conn.execute("UPDATE packs SET status='published' WHERE id=?", (self.pid,))
        self.conn.commit()
        for flag, matrix, status in [
            (0, [], 'pending'),
            (1, [], 'pending'),
            (1, [{'key':'dead_led','critical':True,'passed':False}], 'pending'),
            (1, [{'key':'dead_led','critical':True,'passed':True}], 'dismissed'),
        ]:
            with self.subTest(flag=flag, matrix=matrix, status=status):
                proposal = self.conn.execute(
                    """INSERT INTO ai_proposals (model_code,base_pack_id,base_version,title,
                       plugin_code,guard_passed,matrix_json,status,created_at,updated_at)
                       VALUES ('QA',?,'v1','review',?,?,?,?,?,?)""",
                    (self.pid, pack_manager.DEFAULT_PLUGIN_CODE, flag, json.dumps(matrix),
                     status, db.now_str(), db.now_str()),
                ).lastrowid
                self.conn.commit()
                with patch('hub.agent_runner.commit_candidate_pack') as publish:
                    r = self.client.post(f'/api/proposals/{proposal}/approve', json={})
                    publish.assert_not_called()
                self.assertIn(r.status_code, (400, 403, 409, 422), r.text)
                self.assertEqual(self.conn.execute("SELECT status FROM ai_proposals WHERE id=?", (proposal,)).fetchone()[0], status)
                self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM factory_memory").fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
