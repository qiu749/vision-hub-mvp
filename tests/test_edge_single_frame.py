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


class EdgeContinuousVideoTests(unittest.TestCase):
    """Verify per-frame ONNX/terminal packs run CONTINUOUS real-time video inspection instead of stopping at frame 1."""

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

    def test_desktop_video_runs_continuous_frames_until_end(self):
        capture = Mock()
        capture.get.side_effect = lambda prop: 6.0 if prop == cv2.CAP_PROP_FPS else 3
        capture.isOpened.return_value = True
        capture.read.side_effect = [(True, self.frame), (True, self.frame), (True, self.frame), (False, None)]
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "board.avi").touch()
            with patch.object(edge, "DESKTOP_DIR", directory), patch.object(edge.cv2, "VideoCapture", return_value=capture):
                with self.client.websocket_connect("/ws/stream_video") as socket:
                    socket.send_json({"source_type": "desktop", "filename": "board.avi", "speed": 2.0})
                    msgs = [socket.receive_json() for _ in range(4)]
        frames = [m for m in msgs if m["type"] == "frame"]
        self.assertEqual(len(frames), 3)
        self.assertTrue(all(m["continuous"] and not m["auto_done"] for m in frames))
        self.assertEqual(msgs[-1], {"type": "final", "overall": "NG"})
        self.assertEqual(self.session.process_frame.call_count, 3)
        self.session.finalize.assert_called_once()
        capture.release.assert_called_once()

    def test_network_camera_runs_continuous_stream_until_eof_or_stop(self):
        reader = Mock(fps=8.0)
        reader.open.return_value = (self.frame, None)
        reader.read.side_effect = [self.frame, self.frame, None]
        with patch.object(edge, "NetworkStreamReader", return_value=reader), patch.object(edge.cv2, "VideoWriter"):
            with self.client.websocket_connect("/ws/hikvision_stream") as socket:
                socket.send_json({"stream_url": "rtsp://127.0.0.1/camera"})
                self.assertEqual(socket.receive_json()["type"], "status")
                msgs = [socket.receive_json() for _ in range(4)]
        frames = [m for m in msgs if m["type"] == "frame"]
        self.assertEqual(len(frames), 3)
        self.assertTrue(all(m["continuous"] and not m["auto_done"] for m in frames))
        self.assertEqual(msgs[-1], {"type": "final", "overall": "NG"})
        self.assertEqual(self.session.process_frame.call_count, 3)
        reader.release.assert_called_once()

    def test_webcam_streams_multiple_frames_until_stop(self):
        image = base64.b64encode(cv2.imencode(".jpg", self.frame)[1]).decode("ascii")
        with self.client.websocket_connect("/ws/live_camera") as socket:
            socket.send_json({"type": "start", "bg_jpg_b64": image})
            self.assertEqual(socket.receive_json()["type"], "started")
            socket.send_json({"type": "frame", "jpg_b64": image})
            f1 = socket.receive_json()
            socket.send_json({"type": "frame", "jpg_b64": image})
            f2 = socket.receive_json()
            self.assertEqual(f1["type"], "frame")
            self.assertEqual(f2["type"], "frame")
            self.assertTrue(f1["continuous"] and not f1["auto_done"])
            socket.send_json({"type": "stop"})
            self.assertEqual(socket.receive_json(), {"type": "final", "overall": "NG"})
        self.assertEqual(self.session.process_frame.call_count, 2)
        self.session.finalize.assert_called_once()
