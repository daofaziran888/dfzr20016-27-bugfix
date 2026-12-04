"""质检抽检邀请领域服务：把抽检邀请与某一轮已发布统计报表的真实复核输入绑定。

需求对应：
- 主管提交统计登记得到报告编号后，质检用这份候选清单发出邀请，邀请冻结当时的抽查范围；
- 抽检员接受邀请时可查清是跟原报表继续，还是需要重新确认抽查范围；
- 晚到的复核更正计入哪一轮可回查，新发布的报表不能冒充这份邀请的原来历；
- 报表与抽检使用的输入分别关联同一份真实复核，或说明该更正属于下一轮。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.model_stats import ModelStatsService
from app.services.review_attribution import ReviewAttributionService
from app.store import store

INVITATION_MODULE = "quality_invitation"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


class QualityInvitationService:
    """抽检邀请台账（只追加）：候选清单快照、接收凭据与溯源。"""

    MODULE = INVITATION_MODULE

    def _candidate_scope_from_report(self, report_id: int) -> dict[str, Any] | None:
        """从已发布报表的冻结快照生成候选抽查范围。"""
        report = store.find("model_stats", report_id)
        if report is None:
            return None
        snapshot = report.get("对账快照")
        if not snapshot:
            return None
        scope_items: list[dict[str, Any]] = []
        for pred_item in snapshot.get("evidence", []):
            scope_items.append({
                "预测ID": pred_item["预测ID"],
                "预测登记编号": pred_item.get("预测登记编号", ""),
                "预测分类": pred_item.get("预测分类", ""),
                "核对结论": pred_item.get("核对结论", ""),
                "复核条目": list(pred_item.get("复核条目", [])),
            })
        return {
            "source_report_id": report_id,
            "source_report_code": report.get("登记编号", ""),
            "report_generated_at": report.get("快照生成时间", ""),
            "report_stats_date": report.get("统计日期", ""),
            "reviewed_count": snapshot.get("reviewed_count", 0),
            "correct_count": snapshot.get("correct_count", 0),
            "pending_count": snapshot.get("pending_count", 0),
            "unattributed_count": snapshot.get("unattributed_count", 0),
            "items": scope_items,
            "unattributed": list(snapshot.get("unattributed", [])),
        }

    def issue_invitation(
        self,
        report_id: int,
        inspector: str = "",
        note: str = "",
    ) -> tuple[dict[str, Any] | None, str]:
        """基于某轮已发布报表发出抽检邀请，候选清单在发出时冻结。

        幂等：同一报表同一抽检员的待接受邀请不重复发；重发得到原邀请。
        """
        scope = self._candidate_scope_from_report(report_id)
        if scope is None:
            report = store.find("model_stats", report_id)
            if report is None:
                return None, f"统计报表 {report_id} 不存在，无法发出抽检邀请"
            return None, "该报表缺少冻结明细，不能作为抽检候选清单来源"

        with store.edit(INVITATION_MODULE):
            rows = store.rows(INVITATION_MODULE)
            for existing in rows:
                if (
                    existing.get("来源报表ID") == report_id
                    and existing.get("抽检员") == inspector
                    and existing.get("邀请状态") == "待接受"
                ):
                    return existing, "已存在基于该报表的待接受邀请，沿用原邀请与原候选清单"
            invitation_id = max((int(row.get("id", 0)) for row in rows), default=0) + 1
            entry = {
                "id": invitation_id,
                "邀请编号": f"QINV-{invitation_id:04d}",
                "来源报表ID": report_id,
                "来源报表编号": scope["source_report_code"],
                "报表生成时间": scope["report_generated_at"],
                "抽检员": inspector,
                "邀请状态": "待接受",
                "发出时间": _now(),
                "接受时间": "",
                "备注说明": note,
                "候选清单快照": scope,
            }
            rows.append(entry)
            return entry, "抽检邀请已发出，候选清单已按该轮报表冻结"

    def accept_invitation(self, invitation_id: int) -> tuple[dict[str, Any] | None, str]:
        """抽检员接受邀请：返回原报表去向与当前实际抽查范围的核对结果。"""
        with store.edit(INVITATION_MODULE):
            entry = next(
                (row for row in store.rows(INVITATION_MODULE) if int(row["id"]) == int(invitation_id)),
                None,
            )
            if entry is None:
                return None, f"抽检邀请 {invitation_id} 不存在"
            if entry.get("邀请状态") == "已接受":
                # 接续已接受邀请：不重新发邀请，直接回查原范围与晚到更正。
                trace = self._trace_scope(entry)
                return entry, f"邀请此前已接受，继续沿用原候选清单（{trace['continuation']}）"
            entry["邀请状态"] = "已接受"
            entry["接受时间"] = _now()
        trace = self._trace_scope(entry)
        return entry, f"抽检邀请已接受：{trace['continuation']}"

    def _trace_scope(self, invitation: dict[str, Any]) -> dict[str, Any]:
        """核对邀请冻结范围与当前真实复核输入：继续原报表，或提示重新确认范围。"""
        report_id = int(invitation["来源报表ID"])
        current = ModelStatsService().compute_current_stats()
        frozen = invitation.get("候选清单快照", {})
        frozen_review_ids = {
            int(item["复核记录ID"])
            for pred_item in frozen.get("items", [])
            for item in pred_item.get("复核条目", [])
        }
        current_review_ids = {
            int(item["复核记录ID"])
            for pred_item in current.get("evidence", [])
            for item in pred_item.get("复核条目", [])
        }
        late_review_ids = sorted(current_review_ids - frozen_review_ids)
        late_rounds = [
            ModelStatsService().locate_review_round(rid)
            for rid in late_review_ids
        ]
        late_detail = [
            {
                "复核记录ID": rid,
                "计入轮次": detail.get("round"),
                "message": detail.get("message", ""),
            }
            for rid, detail in zip(late_review_ids, late_rounds)
        ]
        continuation = "跟原报表继续" if not late_review_ids else "存在晚到更正，需重新确认抽查范围"
        return {
            "continuation": continuation,
            "source_report_id": report_id,
            "source_report_code": invitation.get("来源报表编号", ""),
            "frozen_scope_size": frozen.get("reviewed_count", 0),
            "current_reviewed_count": current.get("reviewed_count", 0),
            "late_corrections": late_detail,
        }

    def get_invitation_trace(self, invitation_id: int) -> dict[str, Any]:
        """邀请详情：来源报表、冻结范围、接受状态、晚到更正各属哪一轮。"""
        entry = next(
            (row for row in store.rows(INVITATION_MODULE) if int(row["id"]) == int(invitation_id)),
            None,
        )
        if entry is None:
            return {"found": False, "message": f"抽检邀请 {invitation_id} 不存在"}
        trace = self._trace_scope(entry)
        return {
            "found": True,
            "invitation": {
                "邀请编号": entry.get("邀请编号", ""),
                "来源报表ID": entry.get("来源报表ID"),
                "来源报表编号": entry.get("来源报表编号", ""),
                "抽检员": entry.get("抽检员", ""),
                "邀请状态": entry.get("邀请状态", ""),
                "发出时间": entry.get("发出时间", ""),
                "接受时间": entry.get("接受时间", ""),
            },
            "trace": trace,
            "frozen_scope": entry.get("候选清单快照", {}),
        }

    def trace_review_inputs(self, review_id: int) -> dict[str, Any]:
        """说明一笔真实复核分别被哪些报表/邀请关联，或仍属于下一轮。"""
        ledger = ReviewAttributionService().ledger_for_review(review_id)
        round_info = ModelStatsService().locate_review_round(review_id)
        linked_invitations: list[dict[str, Any]] = []
        for invitation in store.rows(INVITATION_MODULE):
            frozen = invitation.get("候选清单快照", {})
            in_scope = any(
                int(item.get("复核记录ID", -1)) == int(review_id)
                for pred_item in frozen.get("items", [])
                for item in pred_item.get("复核条目", [])
            )
            if in_scope:
                linked_invitations.append({
                    "邀请编号": invitation.get("邀请编号", ""),
                    "来源报表编号": invitation.get("来源报表编号", ""),
                    "邀请状态": invitation.get("邀请状态", ""),
                })
        return {
            "review_id": int(review_id),
            "ledger_events": ledger,
            "report_round": round_info,
            "invitations": linked_invitations,
        }
