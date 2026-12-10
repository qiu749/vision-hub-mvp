import os
import tempfile
import unittest

import cv2
import numpy as np

from core import vision_engine as ve
from core.realtime_inspector import RealtimeInspectionSession
from core.scenes import get_scene


def _make_synthetic_marquee_frames(
    h: int = 320,
    w: int = 480,
    bg_color: tuple[int, int, int] = (12, 14, 16),
    frames_per_step: int = 6,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Build a crisp 6-step synthetic marquee sequence (Step 0 = full-on, Steps 1..5 = distinct asymmetric LED icons)."""
    # Asymmetric 5-icon layout so 0/90/180/270 orientation is unambiguous
    icons = [
        (135, 105, 168, 128),  # top-left bar
        (195, 102, 224, 134),  # top-mid block
        (262, 108, 308, 126),  # top-right wide bar
        (150, 162, 182, 205),  # bottom-left tall icon
        (235, 168, 295, 196),  # bottom-right display segment
    ]
    colors = [
        (90, 255, 90),
        (90, 255, 90),
        (255, 220, 80),
        (80, 190, 255),
        (90, 255, 140),
    ]
    base = np.full((h, w, 3), bg_color, dtype=np.uint8)
    # Add subtle static silkscreen/panel border so non-dark background is realistic
    cv2.rectangle(base, (110, 80), (345, 225), tuple(min(255, c + 14) for c in bg_color), 2)

    frames = []
    # Initial dark/static frames
    for _ in range(4):
        frames.append(base.copy())
    # Step 0: opening full-on frame
    full = base.copy()
    for (x1, y1, x2, y2), col in zip(icons, colors):
        cv2.rectangle(full, (x1, y1), (x2, y2), col, -1)
    for _ in range(frames_per_step + 2):
        frames.append(full.copy())
    for _ in range(2):
        frames.append(base.copy())
    # Steps 1..5: sequential icons
    for (x1, y1, x2, y2), col in zip(icons, colors):
        f = base.copy()
        cv2.rectangle(f, (x1, y1), (x2, y2), col, -1)
        for _ in range(frames_per_step):
            frames.append(f.copy())
        for _ in range(2):
            frames.append(base.copy())
    return np.stack(frames, axis=0), icons


def _write_avi(frames: np.ndarray, fps: float = 30.0) -> str:
    fd, path = tempfile.mkstemp(suffix=".avi")
    os.close(fd)
    h, w = frames.shape[1:3]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    return path


class MarqueeRobustnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dark_frames, cls.icons = _make_synthetic_marquee_frames(bg_color=(10, 12, 14))
        cls.dark_path = _write_avi(cls.dark_frames, fps=30.0)
        cls.dark_tmpl = ve.learn_template_from_video(cls.dark_path, target_w=480)
        cls.dark_tmpl["params"]["disable_color_check"] = True

        cls.nondark_frames, _ = _make_synthetic_marquee_frames(bg_color=(115, 118, 122))
        cls.nondark_path = _write_avi(cls.nondark_frames, fps=30.0)
        cls.nondark_tmpl = ve.learn_template_from_video(cls.nondark_path, target_w=480)
        cls.nondark_tmpl["params"]["disable_color_check"] = True

    @classmethod
    def tearDownClass(cls):
        for p in (cls.dark_path, cls.nondark_path):
            if os.path.isfile(p):
                os.remove(p)

    def test_large_rotation_shift_and_scale_zoom(self):
        # 0.84x scale + 28 deg rotation + (42, -24) shift
        warped_small = ve.warp_frames_simulate_tilt(self.dark_frames, angle_deg=28.0, dx=42, dy=-24, scale=0.84)
        res_s = ve.inspect_frames_with_template(warped_small, 30.0, self.dark_tmpl)
        self.assertEqual(res_s["overall"], "PASS", res_s["defects"])
        self.assertGreaterEqual(res_s["ecc"], 0.88)

        # 1.16x scale + -22 deg rotation + (-32, 18) shift
        warped_big = ve.warp_frames_simulate_tilt(self.dark_frames, angle_deg=-22.0, dx=-32, dy=18, scale=1.16)
        res_b = ve.inspect_frames_with_template(warped_big, 30.0, self.dark_tmpl)
        self.assertEqual(res_b["overall"], "PASS", res_b["defects"])
        self.assertGreaterEqual(res_b["ecc"], 0.88)

    def test_upside_down_180_degree_placement(self):
        flipped = ve.warp_frames_simulate_tilt(self.dark_frames, angle_deg=180.0, dx=16, dy=-12, scale=1.0)
        res = ve.inspect_frames_with_template(flipped, 30.0, self.dark_tmpl)
        self.assertEqual(res["overall"], "PASS", res["defects"])
        self.assertGreaterEqual(res["ecc"], 0.90)

    def test_nondark_ambient_drift_and_corner_glare(self):
        noisy = self.nondark_frames.copy().astype(np.int16)
        # Add smooth overhead lighting flicker (+16 to -14) across frames
        for i in range(len(noisy)):
            drift = int(round(15.0 * np.sin(2.0 * np.pi * i / 18.0)))
            noisy[i] += drift
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        # Inject a bright diffuse glare blob in top-left corner outside the LED board
        for i in range(10, 22):
            cv2.circle(noisy[i], (42, 42), 26, (215, 215, 215), -1)
            noisy[i, :84, :84] = cv2.GaussianBlur(noisy[i, :84, :84], (15, 15), 0)
        res = ve.inspect_frames_with_template(noisy, 30.0, self.nondark_tmpl)
        self.assertEqual(res["overall"], "PASS", res["defects"])

    def test_realtime_mid_run_micro_drift_and_self_healing_bg(self):
        # Simulate slight +6px, -4px fixture bump halfway through live Mode-A run
        frames = self.dark_frames.copy()
        mid = len(frames) // 2
        M = np.float32([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0]])
        for i in range(mid, len(frames)):
            frames[i] = cv2.warpAffine(frames[i], M, (frames.shape[2], frames.shape[1]), borderValue=(10, 12, 14))
        sess = RealtimeInspectionSession(self.dark_tmpl, fps=30.0)
        for f in frames:
            sess.process_frame(f)
        res = sess.finalize()
        self.assertEqual(res["overall"], "PASS", res["defects"])

        # Self-healing non-dark bg: start session on a frame where Icon 0 is ALREADY lit!
        nondark_sess = RealtimeInspectionSession(self.nondark_tmpl, fps=30.0)
        pre_lit = self.nondark_frames[4].copy()  # full-on frame as initial frame 0
        nondark_sess._compute_diff(pre_lit)
        # Once a dark frame arrives, bg_frame should heal down to the real static background!
        nondark_sess._compute_diff(self.nondark_frames[0])
        healed_diff = nondark_sess._compute_diff(self.nondark_frames[4])
        self.assertGreater(int((healed_diff.max(axis=2) > self.nondark_tmpl["params"]["lit_thresh"]).sum()), 1200)

    def test_realtime_finalizes_the_last_segment_before_checking_coverage(self):
        for frame_count, live_step, final_step in (
            (8, 0, 0),    # Just locked, no segment with enough frames yet
            (24, 2, 3),   # Step 3 has two frames and is judged at EOF
            (47, 5, 5),   # One frame of step 6 is insufficient
            (48, 5, 6),   # Two frames of step 6 complete the cycle at EOF
            (54, 6, 6),   # Full normal recording
        ):
            with self.subTest(frame_count=frame_count):
                sess = RealtimeInspectionSession(self.dark_tmpl, fps=30.0)
                for frame in self.dark_frames[:frame_count]:
                    live = sess.process_frame(frame)
                self.assertTrue(live["aligned"])
                self.assertEqual(live["step"], live_step)

                res = sess.finalize()
                uncovered = list(range(final_step + 1, 7))
                self.assertEqual(res["overall"], "NG" if uncovered else "PASS")
                self.assertEqual(res["checked_steps"], 6)
                self.assertEqual(res["test_steps_found"], final_step)
                self.assertEqual(res["ng_count"], len(uncovered))
                self.assertEqual([d["step"] for d in res["defects"]], uncovered)
                self.assertEqual([c["step"] for c in res["ng_cards"]], uncovered)
                for defect in res["defects"]:
                    self.assertIn("未覆盖", defect["reason"])
                self.assertEqual(sess.finalize()["defects"], res["defects"])

    def test_realtime_coverage_and_detected_defects_are_reported_independently(self):
        frames = self.dark_frames[:24].copy()
        x1, y1, x2, y2 = self.icons[0]
        # Remove part of step 2's first icon while keeping enough pixels to match it.
        x_mid = (x1 + x2) // 2
        frames[14:20, y1:y2 + 1, x_mid:x2 + 1] = frames[0, y1:y2 + 1, x_mid:x2 + 1]

        filtered = []

        def filter_observed_defects(defects, _context):
            filtered.extend(defects)
            return []

        pack_with_filter = dict(self.dark_tmpl, manifest={}, plugin_ns={"post_filter_defects": filter_observed_defects})
        scene = get_scene("led_marquee")
        for pack, steps in ((self.dark_tmpl, [2, 4, 5, 6]), (pack_with_filter, [4, 5, 6])):
            with self.subTest(steps=steps):
                sess = scene.create_session(pack, fps=30.0)
                for frame in frames:
                    sess.process_frame(frame)
                res = sess.finalize()
                self.assertEqual(res["overall"], "NG")
                self.assertEqual(res["ng_count"], len(steps))
                self.assertEqual([d["step"] for d in res["defects"]], steps)
                self.assertEqual([c["step"] for c in res["ng_cards"]], steps)
                if pack is self.dark_tmpl:
                    self.assertIn("缺灯", res["defects"][0]["reason"])

        self.assertEqual([d["step"] for d in filtered], [2])
        self.assertIn("缺灯", filtered[0]["reason"])

    def test_redlines_dead_led_and_crosstalk_never_forgiven(self):
        # Real dead LED MUST still be caught as NG!
        res_dead = ve.inspect_frames_with_template(self.dark_frames, 30.0, self.dark_tmpl, simulate_defect="dead_led")
        self.assertEqual(res_dead["overall"], "NG")
        # Real IC crosstalk MUST still be caught as NG!
        res_extra = ve.inspect_frames_with_template(self.dark_frames, 30.0, self.dark_tmpl, simulate_defect="extra_led")
        self.assertEqual(res_extra["overall"], "NG")


if __name__ == "__main__":
    unittest.main()
