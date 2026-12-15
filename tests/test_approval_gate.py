"""Fail-closed 发布门禁：守护红线未全过的提案一律禁止批准发布。"""
import unittest
from unittest import mock

from hub import agent_runner


def _proposal(guard_passed, matrix):
    return {
        "id": 1,
        "model_code": "TEST-GATE-01",
        "status": "pending",
        "proposal_kind": "new_scene",
        "title": "门禁测试提案",
        "scene_type": "surface_defect",
        "draft_zip_path": "/nonexistent/draft.zip",
        "guard_passed": guard_passed,
        "matrix": matrix,
    }


class ApprovalGateTest(unittest.TestCase):
    def test_reject_when_guard_passed_false(self):
        """guard_passed=false 必须拒绝，且不能触碰 pack / 发布。"""
        prop = _proposal(False, [
            {"key": "leak_gate", "label": "防漏检红线", "critical": True, "passed": False},
        ])
        with mock.patch.object(agent_runner, "get_proposal", return_value=prop), \
             mock.patch.object(agent_runner, "_promote_draft_pack") as promote:
            with self.assertRaises(ValueError) as ctx:
                agent_runner.approve_proposal(1)
        self.assertIn("禁止发布", str(ctx.exception))
        self.assertIn("防漏检红线", str(ctx.exception))
        promote.assert_not_called()

    def test_reject_when_critical_item_failed_even_if_flag_true(self):
        """即使 guard_passed 误标为 true，只要 critical 项失败也必须拒绝。"""
        prop = _proposal(True, [
            {"key": "map50_gate", "label": "验证集 mAP50 >= 0.55", "critical": True, "passed": False},
        ])
        with mock.patch.object(agent_runner, "get_proposal", return_value=prop), \
             mock.patch.object(agent_runner, "_promote_draft_pack") as promote:
            with self.assertRaises(ValueError) as ctx:
                agent_runner.approve_proposal(1)
        self.assertIn("禁止发布", str(ctx.exception))
        self.assertIn("mAP50", str(ctx.exception))
        promote.assert_not_called()

    def test_noncritical_failure_does_not_block(self):
        """非关键项失败不应阻止发布（critical:false）。"""
        prop = _proposal(True, [
            {"key": "cosmetic", "label": "外观提示", "critical": False, "passed": False},
        ])
        with mock.patch.object(agent_runner, "get_proposal", return_value=prop), \
             mock.patch.object(agent_runner, "_promote_draft_pack", return_value={"pack_id": 9, "version": "V1.0"}) as promote, \
             mock.patch.object(agent_runner, "add_factory_memory", return_value=None), \
             mock.patch.object(agent_runner.db, "get_conn") as get_conn:
            conn = mock.MagicMock()
            get_conn.return_value = conn
            # 让 UPDATE / commit 不抛异常
            result = agent_runner.approve_proposal(1)
        promote.assert_called_once()
        self.assertEqual(result["ok"], True)


if __name__ == "__main__":
    unittest.main()
