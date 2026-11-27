import base64
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from edge import app as edge


class EdgeSingleFrameTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(edge.app)
        self.addCleanup(self.client.close)
        self.frame = np.zeros((16, 20, 3), dtype=np.uint8)
        self.session = Mock()
        self.session.process_frame.return_value = {
            "vis_bgr": self.frame,
            "status": "OK",
            "step": 1,
            "total_steps": 1,
            "ng_count": 1,
            "angle_deg": 0.0,
            "ecc": 1.0,
            "events": [{"step": 1, "reason": "缺少一个端子"}],
        }
        scene = Mock()
        scene.create_session.return_value = self.session
        station = SimpleNamespace(
            station_id="STATION-01",
            lock=threading.Lock(),
            loaded_pack={"manifest": {"input_mode": "single_frame", "scene_type": "surface_defect"}},
        )
        overrides = patch.multiple(
            edge,
            get_station=Mock(return_value=station),
            get_scene=Mock(return_value=scene),
            _report_final_to_hub=Mock(return_value={"type": "final", "overall": "NG"}),
        )
        overrides.start()
        self.addCleanup(overrides.stop)

    def assert_snapshot_result(self, socket):
        frame = socket.receive_json()
        self.assertEqual(frame["type"], "frame")
        self.assertEqual(frame["state"], "OK")
        self.assertTrue(frame["auto_done"])
        self.assertEqual(frame["events"][0]["status"], "NG")
        self.assertTrue(frame["jpg_b64"])
        self.assertEqual(socket.receive_json(), {"type": "final", "overall": "NG"})
        self.session.process_frame.assert_called_once()
        self.session.finalize.assert_called_once()
        edge._report_final_to_hub.assert_called_once()

    def test_desktop_video_inspects_one_frame(self):
        capture = Mock()
        capture.get.return_value = 15
        capture.isOpened.return_value = True
        capture.read.return_value = (True, self.frame)
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "board.avi").touch()
            with patch.object(edge, "DESKTOP_DIR", directory), patch.object(edge.cv2, "VideoCapture", return_value=capture):
                with self.client.websocket_connect("/ws/stream_video") as socket:
                    socket.send_json({"source_type": "desktop", "filename": "board.avi"})
                    self.assert_snapshot_result(socket)
        capture.read.assert_called_once()
        capture.release.assert_called_once()

    def test_network_camera_inspects_first_frame(self):
        reader = Mock(fps=15.0)
        reader.open.return_value = (self.frame, None)
        with patch.object(edge, "NetworkStreamReader", return_value=reader), patch.object(edge.cv2, "VideoWriter"):
            with self.client.websocket_connect("/ws/hikvision_stream") as socket:
                socket.send_json({"stream_url": "rtsp://127.0.0.1/camera"})
                self.assertEqual(socket.receive_json()["type"], "status")
                self.assert_snapshot_result(socket)
        reader.read.assert_not_called()
        reader.release.assert_called_once()

    def test_webcam_inspects_first_frame(self):
        image = base64.b64encode(cv2.imencode(".jpg", self.frame)[1]).decode("ascii")
        with self.client.websocket_connect("/ws/live_camera") as socket:
            socket.send_json({"type": "start", "bg_jpg_b64": image})
            self.assertEqual(socket.receive_json()["type"], "started")
            socket.send_json({"type": "frame", "jpg_b64": image})
            self.assert_snapshot_result(socket)
        edge.get_scene.return_value.create_session.assert_called_once_with(edge.get_station.return_value.loaded_pack, fps=15.0)
