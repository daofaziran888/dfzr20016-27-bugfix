"""复核对账修复测试：归属、幂等、矛盾裁决、周报证据、质检邀请溯源。"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


@pytest.fixture(autouse=True)
def isolated_store():
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tf:
        db_path = tf.name
    os.environ["WORKBENCH_DB"] = db_path
    for mod in [k for k in list(sys.modules) if k.startswith("app")]:
        del sys.modules[mod]
    yield
    for path in (db_path, os.path.join(os.path.dirname(db_path), "triage.sqlite3")):
        try:
            os.unlink(path)
        except OSError:
            pass


def _seed_row(module: str, **fields):
    from app.store import store
    with store.edit(module):
        rows = store.rows(module)
        nid = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        entry = {"id": nid, "pending": False, "abnormal": False}
        entry.update(fields)
        rows.append(entry)
    return nid


def _confirmed_prediction(pred_id, category="支付退款", code=None):
    _seed_row(
        "intent_predict", id=pred_id, 原始咨询=f"咨询文本{pred_id}", 预测分类=category,
        置信度分数="0.5", 预测时间="2026-11-30 09:00",
        登记编号=code or f"INTE-{pred_id:04d}", 负责人="主管", 生效版本="v1.0",
        备注说明="", status="已确认",
    )


def _review(review_id, pred_id, original, verdict, status="草稿", remark="", code=None):
    return _seed_row(
        "human_review", id=review_id, 原预测分类=original, 人工判定=verdict,
        修正原因=remark or "人工复核", 复核人="坐席甲", 关联预测ID=str(pred_id),
        登记编号=code or f"HUMA-{review_id:04d}", 负责人="坐席甲", 生效版本="v1.0",
        备注说明=remark, status=status,
        pending=status != "已确认", abnormal=False,
    )


class TestReviewAttribution:

    def test_only_linked_confirmed_reviews_counted(self):
        """无关联旧记录不假定匹配；同一预测最多贡献一个已复核数（杜绝 200%）。"""
        from app.services.model_stats import ModelStatsService
        from app.services.human_review import HumanReviewService
        from app.store import store
        baseline_total = sum(
            1 for r in store.rows("intent_predict") if r.get("status") == "已确认"
        )
        _confirmed_prediction(101)
        # 两笔复核都指向同一预测。
        _review(1011, 101, "支付退款", "支付退款")
        _review(1012, 101, "支付退款", "账户登录")
        # 一笔已确认但没有任何可查关联的旧记录（关联字段为空、备注无引用）。
        _seed_row(
            "human_review", id=1099, 原预测分类="播放体验", 人工判定="播放体验",
            修正原因="历史遗留", 复核人="旧坐席", 登记编号="HUMA-1099",
            负责人="旧坐席", 生效版本="v1.0", 备注说明="老系统迁移，无关联",
            status="草稿", pending=True, abnormal=False,
        )
        svc = HumanReviewService()
        svc.run_action(1011, "提交复核")
        svc.run_action(1012, "提交复核")
        svc.run_action(1099, "提交复核")

        stats = ModelStatsService().compute_current_stats()
        assert stats["total_predictions"] == baseline_total + 1
        assert stats["reviewed_count"] == 1          # 同一预测只算一个已复核
        # 复核占比分母含种子预测，分子仍只可能为 1，绝不会出现 200%。
        assert stats["review_ratio"] <= 1.0
        assert stats["unattributed_count"] >= 1      # 无关联旧记录只留痕（含种子与本测试旧记录）
        assert stats["pending_count"] == 1           # 矛盾结论未裁决
        assert stats["correct_count"] == 0           # 待核对不计正确数

    def test_contradiction_resolved_after_formal_correction(self):
        """正式复核更正后按有效结论判断：唯一结论不同意原预测则不计正确。"""
        from app.services.model_stats import ModelStatsService
        from app.services.human_review import HumanReviewService
        _confirmed_prediction(102, category="支付退款")
        _review(1021, 102, "支付退款", "账户登录")
        HumanReviewService().run_action(1021, "提交复核")
        stats = ModelStatsService().compute_current_stats()
        assert stats["reviewed_count"] == 1
        assert stats["correct_count"] == 0
        evidence = next(
            item for item in stats["evidence"] if item["预测ID"] == 102
        )
        assert evidence["核对结论"] == "更正原预测"

    def test_agreeing_review_counts_correct_with_low_confidence_suffix(self):
        """低置信度后缀不应让同意判定被误判为更正。"""
        from app.services.model_stats import ModelStatsService
        from app.services.human_review import HumanReviewService
        _confirmed_prediction(103, category="支付退款(低置信度)")
        _review(1031, 103, "支付退款(低置信度)", "支付退款")
        HumanReviewService().run_action(1031, "提交复核")
        stats = ModelStatsService().compute_current_stats()
        assert any(
            item["预测ID"] == 103 and item["核对结论"] == "同意原预测"
            for item in stats["evidence"]
        )
        assert stats["correct_count"] == 1
        assert stats["reviewed_count"] == 1
        # 种子预测未复核，准确率 = 1 / 全部已确认预测。
        assert stats["accuracy"] == 1 / stats["total_predictions"]

    def test_duplicate_submission_contributes_once_and_keeps_original(self):
        """收到同一更正两次/入口重试：拟更正贡献只记一次，人工原处置仍在。"""
        from app.services.human_review import HumanReviewService
        from app.services.review_attribution import ReviewAttributionService
        from app.store import store
        _confirmed_prediction(104)
        _review(1041, 104, "支付退款", "账户登录")
        svc = HumanReviewService()
        first, _ = svc.run_action(1041, "提交复核")
        # 再次提交完全相同的判定（重试）。
        second, _ = svc.run_action(1041, "提交复核")
        assert first is not None and second is not None
        ledger = ReviewAttributionService().ledger_for_review(1041)
        confirms = [r for r in ledger if r["事件类型"] == "确认"]
        assert len(confirms) == 1
        # 原复核记录本身依旧存在且已确认。
        assert store.find("human_review", 1041)["status"] == "已确认"

    def test_withdrawal_keeps_history_and_drops_from_numerator(self):
        """撤回追加凭据、历史确认保留，但当前分子不再含该复核。"""
        from app.services.human_review import HumanReviewService
        from app.services.model_stats import ModelStatsService
        from app.services.review_attribution import ReviewAttributionService
        _confirmed_prediction(105)
        _review(1051, 105, "支付退款", "支付退款")
        HumanReviewService().run_action(1051, "提交复核")
        HumanReviewService().run_action(1051, "撤回记录")
        ledger = ReviewAttributionService().ledger_for_review(1051)
        assert {r["事件类型"] for r in ledger} == {"确认", "撤回"}
        stats = ModelStatsService().compute_current_stats()
        assert stats["reviewed_count"] == 0
        assert stats["correct_count"] == 0

    def test_reconfirm_after_withdrawal_takes_effect_again(self):
        """确认→撤回→重新确认：最新确认重新生效，历史事件全部可回查。"""
        from app.services.human_review import HumanReviewService
        from app.services.model_stats import ModelStatsService
        from app.services.review_attribution import ReviewAttributionService
        _confirmed_prediction(106)
        _review(1061, 106, "支付退款", "支付退款")
        svc = HumanReviewService()
        svc.run_action(1061, "提交复核")
        svc.run_action(1061, "撤回记录")
        # 重新确认（入口重试同一结论）。
        svc.run_action(1061, "提交复核")
        ledger = ReviewAttributionService().ledger_for_review(1061)
        assert [r["事件类型"] for r in ledger] == ["确认", "撤回", "确认"]
        stats = ModelStatsService().compute_current_stats()
        assert stats["reviewed_count"] == 1
        assert stats["correct_count"] == 1

    def test_legacy_review_linked_via_inquiry_reference(self):
        """无显式关联字段时，备注里的 INQU 引用可反查预测；查不到则不关联。"""
        from app.services.human_review import HumanReviewService
        from app.services.model_stats import ModelStatsService
        # 咨询 + 自动预测（同咨询文本）。
        _seed_row(
            "inquiry", id=107, 用户编号="U7", 咨询内容="退款一直不到账", 咨询渠道="在线",
            登记时间="2026-11-30", 登记编号="INQU-0107", 负责人="t", 生效版本="v1",
            备注说明="", status="已确认",
        )
        _confirmed_prediction(107, category="支付退款")
        from app.store import store
        with store.edit("intent_predict"):
            for row in store.rows("intent_predict"):
                if row["id"] == 107:
                    row["原始咨询"] = "退款一直不到账"
        # 旧复核只有备注里的咨询号，没有关联预测ID。
        _seed_row(
            "human_review", id=1071, 原预测分类="支付退款", 人工判定="支付退款",
            修正原因="历史复核", 复核人="老坐席", 登记编号="HUMA-1071",
            负责人="老坐席", 生效版本="v1.0",
            备注说明="咨询INQU-0107预测置信度不足，需人工复核",
            status="草稿", pending=True, abnormal=False,
        )
        HumanReviewService().run_action(1071, "提交复核")
        stats = ModelStatsService().compute_current_stats()
        assert any(item["预测ID"] == 107 for item in stats["evidence"])
        assert stats["unattributed_count"] == 0

    def test_numerator_matches_confirmed_ledger_details(self):
        """刷新对账凭据时，统计分子与实际确认明细数量对得上。"""
        from app.services.human_review import HumanReviewService
        from app.services.review_attribution import ReviewAttributionService
        _confirmed_prediction(108)
        _confirmed_prediction(109, category="账户登录")
        _review(1081, 108, "支付退款", "支付退款")
        _review(1091, 109, "账户登录", "内容检索")
        svc = HumanReviewService()
        svc.run_action(1081, "提交复核")
        svc.run_action(1091, "提交复核")
        reconciliation = ReviewAttributionService().build_reconciliation()
        evidence_reviews = sum(len(item["复核条目"]) for item in reconciliation["evidence"])
        assert evidence_reviews == 2
        assert reconciliation["reviewed_count"] == 2
        assert reconciliation["correct_count"] == 1


class TestReportEvidence:

    def _published_report(self):
        from app.services.model_stats import ModelStatsService
        from app.services.human_review import HumanReviewService
        _confirmed_prediction(210)
        _review(2101, 210, "支付退款", "支付退款")
        HumanReviewService().run_action(2101, "提交复核")
        svc = ModelStatsService()
        # 刷新统计动作需要挂在一条已存在的 model_stats 记录上。
        anchor = svc.create_entry({
            "统计日期": "2026-11-30", "总预测量": "0", "准确率": "0.00%",
        })[0]
        report, _ = svc.run_action(anchor["id"], "刷新统计")
        return report

    def test_report_freezes_evidence_and_late_review_goes_next_round(self):
        """周报原统计可回查；晚到补录不能改成发布时已存在，只能进下一轮。"""
        from app.services.model_stats import ModelStatsService
        report = self._published_report()
        svc = ModelStatsService()
        evidence = svc.get_report_evidence(report["id"])
        assert evidence["明细可复算"] is True
        assert evidence["snapshot"]["reviewed_count"] == 1
        frozen_ids = [
            item["复核记录ID"]
            for pred in evidence["snapshot"]["evidence"]
            for item in pred["复核条目"]
        ]
        assert 2101 in frozen_ids

        # 报表发布后才确认的晚到更正。
        _review(2102, 210, "支付退款", "账户登录")
        from app.services.human_review import HumanReviewService
        HumanReviewService().run_action(2102, "提交复核")

        # 原报表快照不被改写。
        evidence_after = svc.get_report_evidence(report["id"])
        snapshot_ids = [
            item["复核记录ID"]
            for pred in evidence_after["snapshot"]["evidence"]
            for item in pred["复核条目"]
        ]
        assert snapshot_ids == [2101]
        # 晚到复核在该报表中查不到轮次，属于下一轮。
        location = svc.locate_review_round(2102)
        assert location["round"] is None
        assert "下一轮" in location["message"]

        # 重新刷新后进入新一轮报表。
        anchor2 = svc.create_entry({
            "统计日期": "2026-12-01", "总预测量": "0", "准确率": "0.00%",
        })[0]
        next_report, _ = svc.run_action(anchor2["id"], "刷新统计")
        location2 = svc.locate_review_round(2102)
        assert location2["round"]["report_id"] == next_report["id"]

    def test_legacy_report_without_snapshot_keeps_saved_numbers(self):
        """旧周报仅有保存数字而缺明细：保留数字，明示不可按明细复算。"""
        from app.services.model_stats import ModelStatsService
        from app.store import store
        with store.edit("model_stats"):
            rows = store.rows("model_stats")
            legacy_id = max((int(r.get("id", 0)) for r in rows), default=0) + 1
            rows.append({
                "id": legacy_id, "统计日期": "2026-09-01", "总预测量": "120",
                "准确率": "88.33%", "复核占比": "25.00%", "登记编号": f"MODE-{legacy_id:04d}",
                "负责人": "老主管", "生效版本": "v0.9", "备注说明": "历史周报",
                "status": "已确认", "pending": False, "abnormal": False,
            })
        result = ModelStatsService().get_report_evidence(legacy_id)
        assert result["明细可复算"] is False
        assert result["saved"]["准确率"] == "88.33%"
        assert "不可按当前明细复算" in result["message"]


class TestQualityInvitation:

    def _report_with_one_review(self, pred_id=220, review_id=2201):
        from app.services.model_stats import ModelStatsService
        from app.services.human_review import HumanReviewService
        _confirmed_prediction(pred_id)
        _review(review_id, pred_id, "支付退款", "支付退款")
        HumanReviewService().run_action(review_id, "提交复核")
        svc = ModelStatsService()
        anchor = svc.create_entry({
            "统计日期": "2026-11-30", "总预测量": "0", "准确率": "0.00%",
        })[0]
        report, _ = svc.run_action(anchor["id"], "刷新统计")
        return report

    def test_invitation_freezes_scope_and_accept_traces_continuation(self):
        """接受邀请时可查清跟原报表继续；新报表不能冒充邀请原来历。"""
        from app.services.quality_invitation import QualityInvitationService
        report = self._report_with_one_review()
        qsvc = QualityInvitationService()
        invitation, msg = qsvc.issue_invitation(report["id"], inspector="抽检员A")
        assert invitation is not None
        # 幂等：重复邀请返回原邀请。
        again, msg2 = qsvc.issue_invitation(report["id"], inspector="抽检员A")
        assert again["id"] == invitation["id"]
        assert "沿用原邀请" in msg2

        accepted, accept_msg = qsvc.accept_invitation(invitation["id"])
        assert accepted["邀请状态"] == "已接受"
        assert "跟原报表继续" in accept_msg
        # 接续已接受邀请不新发。
        again_entry, again_msg = qsvc.accept_invitation(invitation["id"])
        assert again_entry["id"] == invitation["id"]
        assert "继续沿用原候选清单" in again_msg

        trace = qsvc.get_invitation_trace(invitation["id"])
        assert trace["invitation"]["来源报表编号"] == report["登记编号"]
        assert trace["trace"]["continuation"] == "跟原报表继续"

    def test_late_correction_flagged_for_scope_reconfirmation(self):
        """晚到更正计入下一轮；接续邀请时提示需重新确认抽查范围。"""
        from app.services.quality_invitation import QualityInvitationService
        from app.services.model_stats import ModelStatsService
        from app.services.human_review import HumanReviewService
        report = self._report_with_one_review(pred_id=230, review_id=2301)
        qsvc = QualityInvitationService()
        invitation, _ = qsvc.issue_invitation(report["id"], inspector="抽检员B")
        qsvc.accept_invitation(invitation["id"])

        # 晚到的复核更正，随后进入新一轮报表。
        _review(2302, 230, "支付退款", "账户安全")
        HumanReviewService().run_action(2302, "提交复核")
        stats_svc = ModelStatsService()
        anchor = stats_svc.create_entry({
            "统计日期": "2026-12-01", "总预测量": "0", "准确率": "0.00%",
        })[0]
        next_report, _ = stats_svc.run_action(anchor["id"], "刷新统计")

        trace = qsvc.get_invitation_trace(invitation["id"])
        assert trace["trace"]["continuation"] == "存在晚到更正，需重新确认抽查范围"
        late = trace["trace"]["late_corrections"]
        assert len(late) == 1 and late[0]["复核记录ID"] == 2302
        assert late[0]["计入轮次"]["report_id"] == next_report["id"]
        # 邀请的原来历仍是旧报表。
        assert trace["invitation"]["来源报表ID"] == report["id"]

    def test_review_inputs_link_report_and_invitation_or_next_round(self):
        """报表与抽检输入可分别关联同一份真实复核；无报表命中时说明属下一轮。"""
        from app.services.quality_invitation import QualityInvitationService
        report = self._report_with_one_review(pred_id=240, review_id=2401)
        qsvc = QualityInvitationService()
        invitation, _ = qsvc.issue_invitation(report["id"], inspector="抽检员C")
        linked = qsvc.trace_review_inputs(2401)
        assert linked["report_round"]["round"]["report_id"] == report["id"]
        assert any(i["邀请编号"] == invitation["邀请编号"] for i in linked["invitations"])

        _review(2402, 240, "支付退款", "账户登录")
        from app.services.human_review import HumanReviewService
        HumanReviewService().run_action(2402, "提交复核")
        late_linked = qsvc.trace_review_inputs(2402)
        assert late_linked["report_round"]["round"] is None
        assert late_linked["invitations"] == []

    def test_invitation_requires_report_with_snapshot(self):
        """缺冻结明细的历史报表不能作为邀请来源。"""
        from app.services.quality_invitation import QualityInvitationService
        from app.store import store
        with store.edit("model_stats"):
            rows = store.rows("model_stats")
            legacy_id = max((int(r.get("id", 0)) for r in rows), default=0) + 1
            rows.append({
                "id": legacy_id, "统计日期": "2026-09-01", "总预测量": "120",
                "准确率": "88.00%", "复核占比": "25.00%",
                "登记编号": f"MODE-{legacy_id:04d}", "负责人": "老主管",
                "生效版本": "v0.9", "备注说明": "历史周报",
                "status": "已确认", "pending": False, "abnormal": False,
            })
        entry, message = QualityInvitationService().issue_invitation(legacy_id)
        assert entry is None
        assert "冻结明细" in message
