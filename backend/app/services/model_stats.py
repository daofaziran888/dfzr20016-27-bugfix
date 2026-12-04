"""模型统计领域服务：汇总意图预测准确率、复核占比等统计指标，为运营决策提供数据支撑。

统计口径修复：
- 复核只按 review_attribution 对账台账归属到同一笔已确认预测，无关联旧记录不假定匹配；
- 同一预测最多贡献一个已复核数，分子与实际确认明细一一对应；
- 正式复核已更正时按有效结论判断是否同意原预测；矛盾未裁决列待核对、不计正确数；
- 周报/统计一旦发布即冻结证据快照，晚到的补录复核只能进下一轮，不能改写已发布数字；
- 旧周报仅保存数字而缺原明细时保留已存数字，并明示不可按当前明细复算。
"""
from __future__ import annotations

from datetime import date
from typing import Any

from app.services.base import BaseModuleService
from app.services.review_attribution import ReviewAttributionService
from app.store import store


def _safe_float(val: Any) -> float:
    """Safely convert a value to float, returning 0.0 on failure."""
    try:
        return float(str(val))
    except (ValueError, TypeError):
        return 0.0


class ModelStatsService(BaseModuleService):
    MODULE = "model_stats"
    ENTITY = "统计指标"
    OPERATION_TERM = "刷新统计"
    ACTION_HOLD = None
    LIST_FIELDS = ["统计日期", "总预测量", "准确率", "复核占比", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["统计日期", "总预测量", "准确率"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"刷新统计": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "刷新统计":
            stats = self.compute_current_stats()
            today = date.today().strftime("%Y-%m-%d")
            new_id = max((int(row.get("id", 0)) for row in store.rows(self.MODULE)), default=0) + 1
            # 证据快照随报表一起冻结：补录的复核只能进下一轮刷新，不能改写本报表。
            new_entry = {
                "id": new_id,
                "统计日期": today,
                "总预测量": str(stats["total_predictions"]),
                "准确率": f"{stats['accuracy']:.2%}",
                "复核占比": f"{stats['review_ratio']:.2%}",
                "登记编号": f"MODE-{new_id:04d}",
                "负责人": entry.get("负责人", "系统"),
                "生效版本": "v1.0",
                "备注说明": f"自动刷新 {today}",
                "status": "已确认",
                "pending": False,
                "abnormal": False,
                "对账快照": self._snapshot_evidence(stats),
                "快照生成时间": stats["generated_at"],
                "明细可复算": True,
            }
            store.rows(self.MODULE).append(new_entry)
            return new_entry, f"{self.ENTITY}已刷新"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    @staticmethod
    def _snapshot_evidence(stats: dict[str, Any]) -> dict[str, Any]:
        """冻结本轮统计的分子与逐条凭据，供周报回查和质检邀请溯源。"""
        return {
            "total_predictions": stats["total_predictions"],
            "reviewed_count": stats["reviewed_count"],
            "correct_count": stats["correct_count"],
            "pending_count": stats["pending_count"],
            "unattributed_count": stats["unattributed_count"],
            "evidence": stats["evidence"],
            "unattributed": stats["unattributed"],
        }

    def compute_current_stats(self) -> dict[str, Any]:
        """基于复核对账台账实时计算当前模型准确率统计。"""
        from datetime import datetime, timezone

        reconciliation = ReviewAttributionService().build_reconciliation()
        predictions = [
            row for row in store.rows("intent_predict")
            if row.get("status") == "已确认"
        ]
        total = reconciliation["total_predictions"]
        stats = {
            "total_predictions": total,
            "reviewed_count": reconciliation["reviewed_count"],
            "correct_count": reconciliation["correct_count"],
            "pending_count": reconciliation["pending_count"],
            "unattributed_count": reconciliation["unattributed_count"],
            "accuracy": reconciliation["accuracy"],
            "review_ratio": reconciliation["review_ratio"],
            "evidence": reconciliation["evidence"],
            "unattributed": reconciliation["unattributed"],
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "high_confidence_ratio": (
                sum(
                    1 for p in predictions
                    if _safe_float(p.get("置信度分数", 0)) >= 0.18
                ) / total if total else 0
            ),
        }
        return stats

    def get_report_evidence(self, report_id: int) -> dict[str, Any]:
        """回查某份已发布统计报表的冻结证据；旧报表缺明细时明示不可复算。"""
        entry = store.find(self.MODULE, report_id)
        if entry is None:
            return {"found": False, "message": f"统计报表 {report_id} 不存在"}
        snapshot = entry.get("对账快照")
        if not snapshot:
            return {
                "found": True,
                "report_id": report_id,
                "登记编号": entry.get("登记编号", ""),
                "统计日期": entry.get("统计日期", ""),
                "status": entry.get("status", ""),
                "saved": {
                    "总预测量": entry.get("总预测量", ""),
                    "准确率": entry.get("准确率", ""),
                    "复核占比": entry.get("复核占比", ""),
                },
                "明细可复算": False,
                "message": "该报表为历史报表，仅保存发布时数字、缺少原始明细，不可按当前明细复算",
            }
        return {
            "found": True,
            "report_id": report_id,
            "登记编号": entry.get("登记编号", ""),
            "统计日期": entry.get("统计日期", ""),
            "status": entry.get("status", ""),
            "快照生成时间": entry.get("快照生成时间", ""),
            "明细可复算": True,
            "saved": {
                "总预测量": entry.get("总预测量", ""),
                "准确率": entry.get("准确率", ""),
                "复核占比": entry.get("复核占比", ""),
            },
            "snapshot": snapshot,
        }

    def locate_review_round(self, review_id: int) -> dict[str, Any]:
        """定位一笔晚到复核计入了哪一轮已发布报表。

        只在发布时间晚于该复核确认时间、且冻结快照里含该复核的报表中命中；
        都没命中则说明它尚属于下一轮，不冒充任何已发布报表的输入。
        """
        review = store.find("human_review", review_id)
        if review is None:
            return {"found": False, "message": f"复核记录 {review_id} 不存在"}
        ledger = ReviewAttributionService().ledger_for_review(review_id)
        confirm_times = [
            row.get("事件时间", "")
            for row in ledger if row.get("事件类型") == "确认"
        ]
        confirmed_at = min(confirm_times) if confirm_times else ""
        hits: list[dict[str, Any]] = []
        for report in store.rows(self.MODULE):
            snapshot = report.get("对账快照")
            if not snapshot:
                continue
            in_snapshot = any(
                item.get("复核记录ID") == review_id
                for pred_item in snapshot.get("evidence", [])
                for item in pred_item.get("复核条目", [])
            ) or any(
                item.get("复核记录ID") == review_id
                for item in snapshot.get("unattributed", [])
            )
            if not in_snapshot:
                continue
            generated = str(report.get("快照生成时间", ""))
            if confirmed_at and generated < confirmed_at:
                # 报表早于复核确认，该复核不可能是这份报表的输入。
                continue
            hits.append({
                "report_id": report["id"],
                "登记编号": report.get("登记编号", ""),
                "统计日期": report.get("统计日期", ""),
                "快照生成时间": generated,
            })
        if not hits:
            return {
                "found": True,
                "review_id": review_id,
                "复核确认时间": confirmed_at,
                "round": None,
                "message": "该复核未进入任何已发布报表，属于下一轮统计",
            }
        first = hits[0]
        return {
            "found": True,
            "review_id": review_id,
            "复核确认时间": confirmed_at,
            "round": first,
            "later_rounds": hits[1:],
            "message": f"该复核计入报表 {first['登记编号']} 及之后 {len(hits) - 1} 轮快照",
        }

    def get_daily_stats(self) -> list[dict[str, Any]]:
        """按日期分组统计。"""
        from collections import Counter
        by_date: dict[str, Counter] = {}
        for row in store.rows("intent_predict"):
            ptime = str(row.get("预测时间", ""))[:10]
            if ptime:
                by_date.setdefault(ptime, Counter())
                by_date[ptime]["total"] += 1
                conf = _safe_float(row.get("置信度分数", 0))
                by_date[ptime]["high_conf"] += 1 if conf >= 0.18 else 0
                by_date[ptime]["low_conf"] += 1 if conf < 0.18 else 0

        return [
            {"date": d, **dict(c)} for d, c in sorted(by_date.items())
        ]
