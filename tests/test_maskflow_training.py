"""Regression coverage for the upstream handoff and lost queue acknowledgements."""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from hub import db
from hub.services import maskflow_training as training


def sample(value):
    image = np.full((32, 40, 3), value, dtype=np.uint8)
    ok, png = cv2.imencode(".png", image)
    assert ok
    return f"board-{value}.png", io.BytesIO(png.tobytes())


class MaskFlowFixture:
    def __init__(self):
        self.files = []
        self.batches = []
        self.requests = []
        self.run = None
        self.installed = False
        self.project = None
        self.lose_batch_ack = True
        self.sam_available = True

    def json(self, method, route, **kwargs):
        body = kwargs.get("json", {})
        self.requests.append((method, route, body))
        if route == "/api/projects":
            if method == "GET":
                return {"projects": [self.project] if self.project else []}
            self.project = {"id": "proj_example", "name": body["name"]}
            return {"project": self.project}
        if route.endswith(("/labels", "/label-prompts")):
            return {}
        if route == "/api/files":
            return {"files": list(self.files)}
        if route == "/api/segment/status":
            return {"modelExists": self.sam_available}
        if route == "/api/files/upload":
            name, upload, mime = kwargs["files"]["files"]
            assert kwargs["data"] == {"projectId": self.project["id"]}
            assert mime == "image/png" and upload.read(4) == b"\x89PNG"
            item = {"id": len(self.files) + 1, "name": name, "status": "unannotated"}
            self.files.append(item)
            return {"files": [item]}
        if route == "/api/tasks":
            return {"tasks": list(self.batches)}
        if route.startswith("/api/tasks/"):
            return {"task": next(task for task in self.batches if task["id"] == route.rsplit("/", 1)[-1])}
        if route == "/api/annotations/batch":
            assert body["mode"] == "concepts"
            task = {"id": f"task_{len(self.batches)}", "type": "batch_auto_annotation",
                    "status": "queued", "projectId": body["projectId"], "files": body["fileIds"]}
            self.batches.append(task)
            if self.lose_batch_ack:
                self.lose_batch_ack = False
                raise training.MaskFlowError("模拟标注请求回执丢失")
            return {"task": task}
        if route.endswith("/trainings/check"):
            count = sum(file["status"] == "confirmed" for file in self.files)
            return {"readiness": {
                "ok": count >= 3, "images": count, "train": int(count >= 1),
                "val": int(count >= 2), "test": int(count >= 3),
                "blockers": [] if count >= 3 else ["还需确认更多样图"],
            }}
        if route == "/api/training/weights":
            return {"available": True, "canManage": True, "writable": True,
                    "catalog": [{"name": "yolo11n.pt"}],
                    "weights": [{"name": "yolo11n.pt"}] if self.installed else []}
        if route == "/api/training/weights/yolo11n.pt/download":
            self.installed = True
            return {"ok": True}
        if route.endswith("/trainings"):
            if method == "GET":
                return {"trainings": [self.run] if self.run else []}
            assert body["confirmedOnly"] and body["split"] == {"train": 70, "val": 20, "test": 10}
            assert body["epochs"] == 1 and body["imageSize"] == 96
            assert self.run is None
            self.run = {"name": body["name"], "id": "train_1", "status": "queued"}
            raise training.MaskFlowError("模拟训练请求回执丢失")
        if route == "/api/trainings/train_1":
            return {"training": self.run}
        raise AssertionError((method, route))

    def finish_annotations(self, found=True):
        task = self.batches[-1]
        task.update(status="completed" if found else "failed",
                    result={"total": len(task["files"]), "processed": len(task["files"]),
                            "noTargets": 0 if found else len(task["files"])})
        if found:
            for file in self.files:
                if file["id"] in task["files"]:
                    file["status"] = "pending"

    def confirm(self):
        for file in self.files:
            if file["status"] == "pending":
                file["status"] = "confirmed"


class MaskFlowTrainingTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(db, "DB_PATH", str(folder / "test.db")))
        self.enterContext(patch.object(db, "STORAGE_DIR", str(folder)))
        self.enterContext(patch.dict(os.environ, {
            "MASKFLOW_URL": "http://maskflow.test",
            "MASKFLOW_API_TOKEN": "test-token",
        }))
        db.init_db()
        self.remote = MaskFlowFixture()
        self.enterContext(patch.object(training.MaskFlowClient, "json", side_effect=self.remote.json))

    def tick(self, times=1):
        for _ in range(times):
            training.advance_jobs()
        return training.list_jobs()[0]

    def test_raw_photos_to_review_to_training_once_after_lost_responses(self):
        job = training.create_job(
            "PCB-10", "detection", "白色接插件 = white electrical connector", [sample(10)],
            epochs=1, image_size=96,
        )
        self.assertEqual("annotating", self.tick(2)["status"])
        self.assertEqual(len(self.remote.batches), 1)
        self.remote.finish_annotations()
        self.assertEqual("needs_review", self.tick(2)["status"])
        self.assertIsNone(self.remote.run)

        self.remote.confirm()
        self.assertEqual("needs_samples", self.tick()["status"])
        training.add_samples(job["id"], [sample(10), sample(20), sample(30)])
        self.assertEqual("annotating", self.tick()["status"])
        self.assertEqual(len(self.remote.files), 3)
        self.assertEqual(self.remote.batches[1]["files"], [2, 3])
        self.remote.finish_annotations()
        self.assertEqual("needs_review", self.tick(2)["status"])

        self.remote.confirm()
        self.assertEqual("preparing", self.tick()["status"])
        self.assertTrue(self.remote.installed)
        self.assertEqual("training", self.tick(2)["status"])
        self.remote.run.update(status="completed", epochs=50, epoch=50, artifacts=[
            {"name": "dataset.zip"}, {"name": "train/weights/best.onnx"},
        ])
        complete = self.tick()
        self.assertEqual(complete["status"], "completed")
        self.assertEqual(complete["downloads"], ["dataset", "onnx", "bundle"])
        self.assertEqual(sum(r[:2] == ("POST", "/api/projects/proj_example/trainings") for r in self.remote.requests), 1)
        self.assertNotIn("test-token", str(complete))

    def test_unmatched_photos_remain_unannotated_and_do_not_restart_batch(self):
        training.create_job("PCB-10", "detection", "白色接插件 = white electrical connector", [sample(10)])
        self.tick(2)
        self.remote.finish_annotations(found=False)
        job = self.tick(3)
        self.assertEqual(job["status"], "needs_samples")
        self.assertEqual(job["unannotated_count"], 1)
        self.assertEqual(len(self.remote.batches), 1)
        self.assertIsNone(self.remote.run)

    def test_missing_weights_can_be_resolved_by_adding_them(self):
        self.remote.sam_available = False
        training.create_job("PCB-10", "detection", "白色接插件 = white electrical connector", [sample(10)])
        self.assertEqual(self.tick()["status"], "needs_weights")
        self.assertFalse(self.remote.batches)
        self.remote.sam_available = True
        self.assertEqual(self.tick(2)["status"], "annotating")
        self.assertEqual(len(self.remote.batches), 1)

    def test_local_token_stays_with_the_local_endpoint(self):
        folder = Path(db.STORAGE_DIR) / ".maskflow-local"
        folder.mkdir()
        (folder / "hub.json").write_text(
            '{"MASKFLOW_URL":"http://127.0.0.1:8300","MASKFLOW_API_TOKEN":"local-token"}',
            encoding="utf-8",
        )
        with patch.object(db, "BASE_DIR", db.STORAGE_DIR), patch.dict(os.environ, {}, clear=True):
            self.assertTrue(training.config()["configured"])
            self.assertEqual(training._client().url, "http://127.0.0.1:8300")
            with patch.dict(os.environ, {"MASKFLOW_URL": "https://remote.test"}):
                self.assertFalse(training.config()["configured"])
