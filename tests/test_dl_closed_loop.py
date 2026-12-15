import io
import json
import os
import tempfile
import unittest
import zipfile
from unittest import mock

import cv2
import numpy as np

from core.runtime.onnx_runner import OnnxModelRunner
from core.scenes import surface_defect
from hub import agent_runner, db
from hub.services import maskflow_training


def _make_image_bytes(w: int = 320, h: int = 240, white_box: tuple[int, int, int, int] = (40, 40, 120, 120), tint: int = 48) -> bytes:
    img = np.full((h, w, 3), (tint, tint + 35, tint), dtype=np.uint8)
    # Draw realistic PCB traces/pads so check_frame_quality sees sharp industrial texture
    for x in range(12, w, 24):
        cv2.line(img, (x, 8), (x, h - 8), (tint + 20, tint + 65, tint + 20), 1)
    for y in range(12, h, 24):
        cv2.line(img, (8, y), (w - 8, y), (tint + 15, tint + 55, tint + 15), 1)
    x1, y1, x2, y2 = white_box
    cv2.rectangle(img, (x1, y1), (x2, y2), (242, 242, 242), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_dataset_zip_bytes(counts_per_image: list[list[int]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, class_ids in enumerate(counts_per_image):
            lines = [f"{cid} 0.5 0.5 0.2 0.2" for cid in class_ids]
            zf.writestr(f"labels/train/img_{idx:03d}.txt", "\n".join(lines) + "\n")
    return buf.getvalue()


class _FakeMaskFlowAPI:
    """In-memory stub of MaskFlowClient.json & MaskFlowClient.request covering Pilot Gate + Auto-Pack."""

    def __init__(self, dataset_zip: bytes, onnx_bytes: bytes):
        self.dataset_zip = dataset_zip
        self.onnx_bytes = onnx_bytes
        self.project = None
        self.files = []
        self.batches = []
        self.annotations_by_file = {}
        self.run = None
        self.installed = True

    def json(self, method, route, **kwargs):
        body = kwargs.get("json", {}) or {}
        if route == "/api/projects":
            if method == "GET":
                return {"projects": [self.project] if self.project else []}
            self.project = {"id": "proj_dl_1", "name": body["name"]}
            return {"project": self.project}
        if route.endswith(("/labels", "/label-prompts")):
            return {"ok": True}
        if route == "/api/files":
            return {"files": list(self.files)}
        if route == "/api/segment/status":
            return {"modelExists": True}
        if route == "/api/files/upload":
            name, _upload, _mime = kwargs["files"]["files"]
            item = {"id": len(self.files) + 1, "name": name, "status": "unannotated"}
            self.files.append(item)
            return {"files": [item]}
        if route == "/api/annotations":
            fid = int((kwargs.get("params") or {}).get("fileId", 0))
            return {"annotations": self.annotations_by_file.get(fid, [])}
        if route == "/api/tasks":
            return {"tasks": list(self.batches)}
        if route.startswith("/api/tasks/"):
            tid = route.rsplit("/", 1)[-1]
            return {"task": next(t for t in self.batches if t["id"] == tid)}
        if route == "/api/annotations/batch":
            fids = list(body["fileIds"])
            task = {
                "id": f"task_{len(self.batches) + 1}",
                "type": "batch_auto_annotation",
                "status": "completed",
                "projectId": body["projectId"],
                "files": fids,
                "result": {"total": len(fids), "processed": len(fids), "noTargets": 0},
            }
            self.batches.append(task)
            for fid in fids:
                for f in self.files:
                    if f["id"] == fid:
                        f["status"] = "pending"
                self.annotations_by_file[fid] = [
                    {"label": "白色接插件", "bbox": [40, 40, 120, 120], "score": 0.92}
                ]
            return {"task": task}
        if route.endswith("/trainings/check"):
            confirmed = sum(f["status"] == "confirmed" for f in self.files)
            ok = confirmed >= 2
            return {
                "readiness": {
                    "ok": ok,
                    "images": confirmed,
                    "train": max(1, confirmed - 1),
                    "val": 1 if ok else 0,
                    "test": 1 if ok else 0,
                    "blockers": [] if ok else ["请确认全部样图"],
                }
            }
        if route == "/api/training/weights":
            return {
                "available": True,
                "canManage": True,
                "writable": True,
                "catalog": [{"name": "yolo11n.pt"}],
                "weights": [{"name": "yolo11n.pt"}],
            }
        if route.endswith("/trainings"):
            if method == "GET":
                return {"trainings": [self.run] if self.run else []}
            self.run = {
                "name": body["name"],
                "id": "train_dl_1",
                "status": "completed",
                "epoch": 50,
                "epochs": 50,
                "headline": {"mAP50": 0.962},
                "artifacts": [
                    {"name": "dataset.zip"},
                    {"name": "train/weights/best.onnx"},
                ],
            }
            return {"training": self.run}
        if route == "/api/trainings/train_dl_1":
            return {"training": self.run}
        raise AssertionError((method, route))

    def request(self, method, route, **kwargs):
        class _Resp:
            def __init__(self, data: bytes):
                self.content = data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        if "dataset.zip" in route:
            return _Resp(self.dataset_zip)
        return _Resp(self.onnx_bytes)

    def confirm_all(self):
        for f in self.files:
            if f["status"] == "pending":
                f["status"] = "confirmed"


class DeepLearningClosedLoopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_storage = db.STORAGE_DIR
        self._orig_db = db.DB_PATH
        db.STORAGE_DIR = self._tmp.name
        db.DB_PATH = os.path.join(self._tmp.name, "test_hub.db")
        for sub in ("packs", "videos", "results", "previews", "agent_evidence", "maskflow_jobs", "router_media"):
            os.makedirs(os.path.join(db.STORAGE_DIR, sub), exist_ok=True)
        db.init_db()

    def tearDown(self):
        db.STORAGE_DIR = self._orig_storage
        db.DB_PATH = self._orig_db
        self._tmp.cleanup()

    def test_chinese_label_parsing_and_semantic_mode(self):
        parsed = maskflow_training._parse_labels("白色接插件、黄色接插件\n黑色蜂鸣器")
        self.assertEqual(list(parsed.keys()), ["白色接插件", "黄色接插件", "黑色蜂鸣器"])
        self.assertTrue(all(en.isascii() and len(en) > 3 for en in parsed.values()))

        # Backward compatibility with explicit "中文 = English"
        compat = maskflow_training._parse_labels("白色接插件 = white PCB connector")
        self.assertEqual(compat, {"白色接插件": "white PCB connector"})

        self.assertEqual(maskflow_training.infer_judgement_mode(["白色接插件", "黄色接插件"]), "counting")
        self.assertEqual(maskflow_training.infer_judgement_mode(["表面划痕", "油污"]), "defect")

    def test_yolo_seg_runner_and_onnx_guard_matrix(self):
        class _FakeIO:
            def __init__(self, name, shape):
                self.name = name
                self.shape = shape

        class _FakeSegSession:
            def get_inputs(self):
                return [_FakeIO("images", [1, 3, 640, 640])]

            def get_outputs(self):
                return [_FakeIO("output0", [1, 37, 64]), _FakeIO("output1", [1, 32, 160, 160])]

            def run(self, _outs, feed):
                x = feed["images"]
                bright_ratio = float(np.mean(x > 0.72))
                det = np.zeros((1, 37, 64), dtype=np.float32)
                proto = np.zeros((1, 32, 160, 160), dtype=np.float32)
                proto[0, 0, 20:80, 20:80] = 4.0
                if bright_ratio > 0.02:
                    det[0, 0, 0] = 160.0
                    det[0, 1, 0] = 213.3
                    det[0, 2, 0] = 160.0
                    det[0, 3, 0] = 213.3
                    det[0, 4, 0] = 0.92
                    det[0, 5, 0] = 1.0
                return [det, proto]

        with mock.patch("core.runtime.onnx_runner.ort.InferenceSession", return_value=_FakeSegSession()):
            runner = OnnxModelRunner(
                b"FAKE_ONNX_SEG_BYTES" * 10,
                {"protocol": "auto", "class_names": ["白色接插件"]},
            )
            self.assertEqual(runner.protocol, "yolo_seg")

            img = cv2.imdecode(np.frombuffer(_make_image_bytes(), np.uint8), cv2.IMREAD_COLOR)
            out = runner.infer(img, {"anomaly_score_thresh": 0.4})
            self.assertEqual(len(out["defects"]), 1)
            self.assertEqual(out["defects"][0]["region"], "白色接插件")
            self.assertEqual(len(out["seg_masks"]), 1)
            self.assertGreater(int(np.count_nonzero(out["seg_masks"][0])), 50)

            ref_path = os.path.join(db.STORAGE_DIR, "router_media", "seg_ref.png")
            cv2.imwrite(ref_path, img)

            loaded_pack = {
                "params": {
                    "mode": "onnx",
                    "onnx_protocol": "yolo_seg",
                    "labels": ["白色接插件"],
                    "anomaly_score_thresh": 0.4,
                    "judgement_mode": "counting",
                    "expected_counts": {"白色接插件": 1},
                },
                "ref_bgr": img,
                "onnx_bytes": b"FAKE_ONNX_SEG_BYTES" * 10,
                "onnx_spec": {"protocol": "yolo_seg", "class_names": ["白色接插件"]},
                "onnx_runner": runner,
                "plugin_ns": {},
            }
            cases = surface_defect.SurfaceDefectScene().run_guard_scenarios(loaded_pack, loaded_pack, ref_path)
            self.assertEqual(len(cases), 3)
            self.assertTrue(all(c["passed"] for c in cases), f"Guard cases failed: {cases}")
            self.assertEqual(cases[2]["expected"], "NG")
            self.assertEqual(cases[2]["actual"], "拦截")

    def test_pilot_gate_stop_loss_and_auto_pack_closed_loop(self):
        media_path = os.path.join(db.STORAGE_DIR, "router_media", "pcb_sample.png")
        with open(media_path, "wb") as f:
            f.write(_make_image_bytes(tint=24))

        conn = db.get_conn()
        now = db.now_str()
        conn.execute(
            "INSERT INTO agent_sessions (id, title, created_at, updated_at) VALUES (?,?,?,?)",
            ("sess-dl-1", "DL Test", now, now),
        )
        cur = conn.execute(
            """INSERT INTO ai_proposals
               (model_code, base_pack_id, title, diagnosis, status, proposal_kind, scene_type, input_intent, media_path, session_id, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            ("PCB-DL-01", 0, "PCB-DL-01 新场景", "测试深度学习闭环", "need_training_data", "new_scene", "surface_defect", "白色接插件", media_path, "sess-dl-1", now, now),
        )
        pid = cur.lastrowid
        conn.commit()
        conn.close()

        dataset_zip = _make_dataset_zip_bytes([[0], [0], [0]])
        fake_onnx = b"FAKE_ONNX_DET_MODEL_PAYLOAD" * 8
        fake_api = _FakeMaskFlowAPI(dataset_zip=dataset_zip, onnx_bytes=fake_onnx)

        class _FakeIO:
            def __init__(self, name, shape):
                self.name = name
                self.shape = shape

        class _FakeDetSession:
            def get_inputs(self):
                return [_FakeIO("images", [1, 3, 640, 640])]

            def get_outputs(self):
                return [_FakeIO("output0", [1, 5, 64])]

            def run(self, _outs, feed):
                x = feed["images"]
                det = np.zeros((1, 5, 64), dtype=np.float32)
                if float(np.mean(x > 0.72)) > 0.02:
                    det[0, 0, 0] = 160.0
                    det[0, 1, 0] = 213.3
                    det[0, 2, 0] = 160.0
                    det[0, 3, 0] = 213.3
                    det[0, 4, 0] = 0.91
                return [det]

        with (
            mock.patch.dict(os.environ, {"MASKFLOW_URL": "http://maskflow.test", "MASKFLOW_API_TOKEN": "tok"}),
            mock.patch.object(maskflow_training.MaskFlowClient, "json", side_effect=fake_api.json),
            mock.patch.object(maskflow_training.MaskFlowClient, "request", side_effect=fake_api.request),
            mock.patch("core.runtime.onnx_runner.ort.InferenceSession", return_value=_FakeDetSession()),
        ):
            # Step A: Create job with pilot_first=True + 2 distinct samples
            job = maskflow_training.create_job(
                "PCB-DL-01",
                "detection",
                "白色接插件",
                [("sample2.png", io.BytesIO(_make_image_bytes(tint=40)))],
                proposal_media=media_path,
                proposal_id=pid,
                pilot_first=True,
            )
            self.assertEqual(job["proposal_id"], pid)
            self.assertTrue(job["pilot_first"])

            # Step B: Advance worker: uploads 2 images, runs SAM3 pilot on ONLY 1st image -> pilot_ready
            maskflow_training.advance_jobs()
            self.assertEqual(len(fake_api.batches), 1)
            self.assertEqual(len(fake_api.batches[0]["files"]), 1)

            maskflow_training.advance_jobs()
            j_pilot = maskflow_training.get_job_for_proposal(pid)
            self.assertEqual(j_pilot["status"], "pilot_ready")
            self.assertEqual(j_pilot["stage_key"], "pilot")
            self.assertTrue(os.path.isfile(j_pilot["pilot_preview_local"]))

            # Step C: Agent refines prompt round 1 & round 2; round 3 blocked by 2-round stop-loss!
            j_r1 = maskflow_training.refine_pilot_prompts(job["id"], {"白色接插件": "small white 4-pin PCB connector"})
            self.assertEqual(j_r1["pilot_retry_count"], 1)
            maskflow_training.advance_jobs()

            j_r2 = maskflow_training.refine_pilot_prompts(job["id"], {"白色接插件": "white rectangular socket on green PCB"})
            self.assertEqual(j_r2["pilot_retry_count"], 2)
            self.assertTrue(j_r2["pilot_stop_loss"])
            maskflow_training.advance_jobs()

            with self.assertRaises(maskflow_training.MaskFlowError):
                maskflow_training.refine_pilot_prompts(job["id"], {"白色接插件": "third retry blocked"})

            # Step D: Confirm pilot -> batch annotates remaining sample -> needs_review
            maskflow_training.confirm_pilot_and_batch(job["id"])
            maskflow_training.advance_jobs()
            maskflow_training.advance_jobs()
            j_rev = maskflow_training.get_job_for_proposal(pid)
            self.assertEqual(j_rev["status"], "needs_review")
            self.assertEqual(j_rev["stage_key"], "review")

            # Step E: Engineer confirms in MaskFlow -> auto-trains -> completed -> AUTO-PACKS into Proposal!
            fake_api.confirm_all()
            maskflow_training.advance_jobs()

            j_done = maskflow_training.get_job_for_proposal(pid)
            self.assertEqual(j_done["status"], "completed")
            self.assertEqual(j_done["stage_key"], "ready")
            self.assertTrue(j_done["auto_pack"]["ok"])
            self.assertEqual(j_done["auto_pack"]["expected_counts"], {"白色接插件": 1})

            # Verify linked Proposal is now pending, guard_passed=True, and has draft_zip_path!
            prop = agent_runner.get_proposal(pid)
            self.assertEqual(prop["status"], "pending")
            self.assertTrue(prop["guard_passed"])
            self.assertTrue(os.path.isfile(prop["draft_zip_path"]))
            self.assertEqual(prop["after_params"]["expected_counts"], {"白色接插件": 1})

            # Verify 1-click approve_proposal promotes to formal V1.0 pack!
            pub = agent_runner.approve_proposal(pid, push_station_id="NONE", save_memory=True)
            self.assertTrue(pub["ok"])
            self.assertEqual(pub["published"]["version"], "V1.0")
            self.assertEqual(pub["proposal"]["status"], "approved")

    def test_inspection_spec_ecc_transfer_slot_check_and_map_gate(self):
        from hub.services import inspection_spec

        # 1. Task-first InspectionSpec compiler checks
        sp_slot = inspection_spec.compile_inspection_spec("检查底部黄白接插件是否错插或漏装", scene_type="surface_defect")
        self.assertEqual(sp_slot["judgement_mode"], "slot_check")
        self.assertEqual(sp_slot["annotation_engine"], "ecc_transfer")

        sp_state = inspection_spec.compile_inspection_spec("检查白色接插件是否反插或浮高", labels=["白色接插件"])
        self.assertEqual(sp_state["judgement_mode"], "state_check")
        self.assertEqual(sp_state["target_labels"], ["白色接插件_OK", "白色接插件_NG"])

        sp_def = inspection_spec.compile_inspection_spec("检查表面划痕与油污")
        self.assertEqual(sp_def["judgement_mode"], "defect")
        self.assertEqual(sp_def["annotation_engine"], "sam3_pilot")

        # 2. ECC rigid transfer + missing-part presence guard (skips missing part cleanly!)
        tmpl = cv2.imdecode(np.frombuffer(_make_image_bytes(320, 240, (40, 40, 120, 120), tint=48), np.uint8), cv2.IMREAD_COLOR)
        # Add a second distinct yellow connector on template
        cv2.rectangle(tmpl, (180, 140), (260, 200), (40, 210, 245), -1)
        # Target board: missing the white connector (replaced with green PCB) but yellow connector intact!
        tgt = tmpl.copy()
        cv2.rectangle(tgt, (38, 38), (122, 122), (48, 83, 48), -1)
        golden = [
            {"id": "S1", "label": "白色接插件", "bbox": [40, 40, 120, 120]},
            {"id": "S2", "label": "黄色接插件", "bbox": [180, 140, 260, 200]},
        ]
        kept, skipped = inspection_spec.project_boxes_with_presence_check(tmpl, tgt, golden, np.eye(2, 3, dtype=np.float32))
        self.assertEqual([b["label"] for b in kept], ["黄色接插件"])
        self.assertEqual([b["label"] for b in skipped], ["白色接插件"])

        # 3. Letterbox coordinate restoration + slot_check anti-swap redline!
        class _FakeIO:
            def __init__(self, name, shape):
                self.name = name
                self.shape = shape

        class _FakeTwoClassSession:
            def get_inputs(self):
                return [_FakeIO("images", [1, 3, 640, 640])]

            def get_outputs(self):
                return [_FakeIO("output0", [1, 6, 64])]

            def run(self, _outs, feed):
                x = feed["images"][0]  # CHW RGB in [0,1] after 640x640 letterbox of 320x240 -> scale=2.0, pad_y=80
                # Check top-left patch (40..120, 40..120) -> lb (80..240, 160..320)
                # Check bot-right patch (180..260, 140..200) -> lb (360..520, 360..480)
                det = np.zeros((1, 6, 64), dtype=np.float32)
                p1 = x[:, 170:310, 90:230]   # RGB
                p2 = x[:, 370:470, 370:510]
                for idx, (patch, cx, cy, bw, bh) in enumerate([
                    (p1, 160.0, 240.0, 160.0, 160.0),
                    (p2, 440.0, 420.0, 160.0, 120.0),
                ]):
                    r_m, g_m, b_m = float(patch[0].mean()), float(patch[1].mean()), float(patch[2].mean())
                    if r_m > 0.72 and g_m > 0.72 and b_m > 0.72:
                        det[0, 0:4, idx] = [cx, cy, bw, bh]
                        det[0, 4, idx] = 0.94  # class 0: 白色接插件
                    elif r_m > 0.72 and g_m > 0.62 and b_m < 0.35:
                        det[0, 0:4, idx] = [cx, cy, bw, bh]
                        det[0, 5, idx] = 0.93  # class 1: 黄色接插件
                return [det]

        with mock.patch("core.runtime.onnx_runner.ort.InferenceSession", return_value=_FakeTwoClassSession()):
            runner = OnnxModelRunner(b"FAKE_ONNX_2CLS" * 10, {"protocol": "yolo_det", "class_names": ["白色接插件", "黄色接插件"]})
            self.assertTrue(runner.use_letterbox)
            ref_path = os.path.join(db.STORAGE_DIR, "router_media", "slot_ref.png")
            cv2.imwrite(ref_path, tmpl)
            loaded_pack = {
                "params": {
                    "mode": "onnx",
                    "onnx_protocol": "yolo_det",
                    "labels": ["白色接插件", "黄色接插件"],
                    "anomaly_score_thresh": 0.4,
                    "judgement_mode": "slot_check",
                    "canonical_slots": [
                        {"id": "S1", "expected_class": "白色接插件", "bbox_norm": [40/320, 40/240, 120/320, 120/240]},
                        {"id": "S2", "expected_class": "黄色接插件", "bbox_norm": [180/320, 140/240, 260/320, 200/240]},
                    ],
                },
                "ref_bgr": tmpl,
                "onnx_bytes": b"FAKE_ONNX_2CLS" * 10,
                "onnx_spec": {"protocol": "yolo_det", "class_names": ["白色接插件", "黄色接插件"]},
                "onnx_runner": runner,
                "plugin_ns": {},
            }
            cases = surface_defect.SurfaceDefectScene().run_guard_scenarios(loaded_pack, loaded_pack, ref_path)
            keys = [c["key"] for c in cases]
            self.assertIn("onnx_swap", keys)
            self.assertTrue(all(c["passed"] for c in cases), f"Slot-check guard cases failed: {cases}")


if __name__ == "__main__":
    unittest.main()
