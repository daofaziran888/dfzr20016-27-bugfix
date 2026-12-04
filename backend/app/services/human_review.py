"""人工复核领域服务：低置信度预测转人工判定，修正结果回流到分类反馈训练。"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.base import BaseModuleService
from app.services.review_attribution import ReviewAttributionService
from app.store import store


class HumanReviewService(BaseModuleService):
    MODULE = "human_review"
    ENTITY = "复核记录"
    OPERATION_TERM = "提交复核"
    ACTION_HOLD = None
    # 关联预测ID 是与同一笔预测的可查关联；不强制必填，缺失时按备注/咨询号解析，仍查不到则不假定匹配。
    LIST_FIELDS = ["原预测分类", "人工判定", "修正原因", "复核人", "关联预测ID", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["原预测分类", "人工判定", "修正原因"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"提交复核": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        """重写 run_action，将本模块修改与跨模块反馈/对账台账分开。"""
        with store.edit(self.MODULE):
            entry, msg = self._run_action_core(entry_id, action)
        if entry is None:
            return entry, msg
        if action == "提交复核":
            # 复核归属在提交时落定，台账只追加；重复提交同一结论由台账幂等去重。
            ledger_entry = ReviewAttributionService().record_confirmation(entry)
            if entry.get("人工判定") != entry.get("原预测分类"):
                self._feedback_to_label_training(entry)
            if ledger_entry.get("事件类型") == "确认" and ledger_entry.get("关联预测ID") is None:
                msg = f"{msg}（未找到可查关联预测，该复核不计入复核统计）"
            return entry, msg
        if action == "撤回记录":
            # 撤回只追加凭据，历史确认条目保留，主管重算时仍能回查原处置。
            ReviewAttributionService().record_withdrawal(entry)
        return entry, msg

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        return self._run_action_core(entry_id, action)

    def _run_action_core(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "提交复核":
            # 延迟导入避免模块加载期的循环依赖。
            from app.services.review_attribution import resolve_prediction_id
            linked = resolve_prediction_id(entry)
            if linked is not None:
                entry["关联预测ID"] = str(linked)
            if entry.get("人工判定") != entry.get("原预测分类"):
                entry["abnormal"] = True
            else:
                entry["abnormal"] = False
            entry["复核人"] = entry.get("复核人") or entry.get("负责人", "系统")
            entry["status"] = "已确认"
            entry["pending"] = False
            return entry, f"{self.ENTITY}已{action}"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def _feedback_to_label_training(self, review: dict[str, Any]) -> None:
        """复核修正结果回流到标注工具（在 edit 上下文外）。"""
        with store.edit("label_tool"):
            label_rows = store.rows("label_tool")
            label_id = max((int(row.get("id", 0)) for row in label_rows), default=0) + 1
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            label_rows.append({
                "id": label_id,
                "原始文本": review.get("修正原因", ""),
                "标注类别": review.get("人工判定", ""),
                "标注人员": review.get("复核人", "系统反馈"),
                "标注日期": now,
                "登记编号": f"LABE-{label_id:04d}",
                "负责人": review.get("负责人", ""),
                "生效版本": review.get("生效版本", "v1.0"),
                "备注说明": f"来源：复核修正 HUMA-{review['id']:04d}",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            })