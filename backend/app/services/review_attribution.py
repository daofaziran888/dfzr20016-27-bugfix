"""复核对账领域服务：把人工复核按可查关联归属到同一笔预测。

设计要点（对应复核统计修复需求）：

- 只计与同一笔预测有可查关联的已确认复核；无关联旧记录只在台账留痕，不假定匹配。
- 同一预测最多贡献一个「已复核数」；重复提交/入口重试的拟更正只记一次，人工原处置保留。
- 正式复核已更正时按这笔有效结论判断是否同意原预测；同一预测仍有互相矛盾且未裁决
  的结论时列「待核对」，不计入正确数。
- 台账（review_attribution）只追加：撤回与更正都不改写历史条目，保证周报原统计与证据可回查。
- 统计分子（已复核数/正确数）始终由台账实际确认明细推导，刷新即可对账。
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from app.store import store

LEDGER_MODULE = "review_attribution"

# 自动转复核备注里携带的咨询/预测引用，例如「咨询INQU-0007预测置信度不足」。
_INQUIRY_REF = re.compile(r"INQU-(\d{1,})")
# 历史手工备注里可能直接写了预测流水号，例如 INTE-0012。
_PRED_REF = re.compile(r"INTE-(\d{1,})")
# 低置信度预测分类后缀，比对时两侧都要剥掉，避免「支付退款」与「支付退款(低置信度)」误判为不一致。
_LOW_CONF_SUFFIX = "(低置信度)"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def normalize_category(value: Any) -> str:
    """剥掉低置信度后缀并去空白，得到用于比对的规范分类。"""
    return str(value or "").strip().removesuffix(_LOW_CONF_SUFFIX).strip()


def _coerce_int(value: Any) -> int | None:
    try:
        if value is None or str(value).strip() == "":
            return None
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def resolve_prediction_id(review: dict[str, Any]) -> int | None:
    """按可查关联解析复核归属的预测 id；查不到真实预测时返回 None，绝不假定匹配。

    优先级：
    1. 复核记录显式携带的「关联预测ID」（新入口/重试入口都会带）。
    2. 备注/修正原因中的 INTE-#### 预测流水号。
    3. 备注中的 INQU-#### 咨询号，再由咨询文本反查该咨询触发的预测。
    任何路径都必须落到一确实存在的预测记录上，否则视为无关联。
    """
    explicit = _coerce_int(review.get("关联预测ID"))
    if explicit is not None and store.find("intent_predict", explicit) is not None:
        return explicit

    haystack = f"{review.get('备注说明', '')} {review.get('修正原因', '')}"
    for match in _PRED_REF.finditer(haystack):
        pred_id = int(match.group(1))
        if store.find("intent_predict", pred_id) is not None:
            return pred_id

    inquiry_match = _INQUIRY_REF.search(haystack)
    if inquiry_match:
        inquiry_id = int(inquiry_match.group(1))
        inquiry = store.find("inquiry", inquiry_id)
        if inquiry is not None:
            inquiry_text = inquiry.get("咨询内容", "")
            for pred in store.rows("intent_predict"):
                if pred.get("原始咨询") == inquiry_text:
                    return int(pred["id"])
    return None


class ReviewAttributionService:
    """复核对账台账：只追加的归属凭据 + 实时对账。"""

    MODULE = LEDGER_MODULE

    # ---- 台账写入（只追加） -------------------------------------------------

    def record_confirmation(self, review: dict[str, Any]) -> dict[str, Any]:
        """一笔复核确认（含重试/重复更正）后追加台账条目。

        幂等：同一复核同一结论（人工判定）只贡献一次；重复提交或入口重试时，
        拟更正的复核贡献只记一次，人工原处置条目继续存在。
        """
        review_id = int(review["id"])
        conclusion = str(review.get("人工判定", "")).strip()
        with store.edit(LEDGER_MODULE):
            rows = store.rows(LEDGER_MODULE)
            # 仅当该复核的最后一条事件就是同一结论的确认时才视为重复提交；
            # 撤回之后重新确认必须追加新事件，让最新事件重新生效。
            own_events = [
                row for row in rows if int(row.get("复核记录ID")) == review_id
            ]
            latest = own_events[-1] if own_events else None
            if (
                latest is not None
                and latest.get("事件类型") == "确认"
                and latest.get("结论") == conclusion
            ):
                return latest
            prediction_id = resolve_prediction_id(review)
            entry = {
                "id": max((int(row.get("id", 0)) for row in rows), default=0) + 1,
                "事件类型": "确认",
                "复核记录ID": review_id,
                "复核登记编号": review.get("登记编号", f"HUMA-{review_id:04d}"),
                "关联预测ID": prediction_id,
                "原预测分类": str(review.get("原预测分类", "")),
                "结论": conclusion,
                "复核人": review.get("复核人", ""),
                "事件时间": _now(),
                "来源备注": str(review.get("备注说明", "")),
            }
            rows.append(entry)
            return entry

    def record_withdrawal(self, review: dict[str, Any]) -> dict[str, Any]:
        """复核撤回时追加撤回凭据，历史确认条目原样保留。"""
        review_id = int(review["id"])
        with store.edit(LEDGER_MODULE):
            rows = store.rows(LEDGER_MODULE)
            entry = {
                "id": max((int(row.get("id", 0)) for row in rows), default=0) + 1,
                "事件类型": "撤回",
                "复核记录ID": review_id,
                "复核登记编号": review.get("登记编号", f"HUMA-{review_id:04d}"),
                "关联预测ID": resolve_prediction_id(review),
                "原预测分类": str(review.get("原预测分类", "")),
                "结论": str(review.get("人工判定", "")).strip(),
                "复核人": review.get("复核人", ""),
                "事件时间": _now(),
                "来源备注": str(review.get("备注说明", "")),
            }
            rows.append(entry)
            return entry

    # ---- 对账读取 -----------------------------------------------------------

    def _active_confirmations(self) -> list[dict[str, Any]]:
        """当前仍然有效的确认条目。

        台账按事件顺序只追加：每笔复核以最后一条事件为准——最后是「撤回」则失效，
        最后是「确认」则取最后一次确认；确认后又撤回、再重新确认的复核可重新生效。
        同时要求复核记录当前状态仍为已确认。
        """
        review_status = {
            int(row["id"]): row.get("status")
            for row in store.rows("human_review")
        }
        latest_event: dict[int, dict[str, Any]] = {}
        for row in store.rows(LEDGER_MODULE):
            latest_event[int(row.get("复核记录ID"))] = row
        active: list[dict[str, Any]] = []
        for review_id, event in latest_event.items():
            if event.get("事件类型") != "确认":
                continue
            if review_status.get(review_id) != "已确认":
                continue
            active.append(event)
        return active

    def build_reconciliation(self) -> dict[str, Any]:
        """以已确认预测为基准做复核对账，返回分子与逐条凭据。

        - reviewed：每个有真实关联预测的预测最多计 1。
        - correct：该预测的有效结论唯一且同意原预测（正式更正按更正后的有效结论判断）。
        - pending：同一预测存在互相矛盾且未裁决的结论，列待核对，不计正确数。
        - 无关联的已确认复核进入 unattributed，不假定匹配、不进分子。
        """
        predictions = [
            row for row in store.rows("intent_predict")
            if row.get("status") == "已确认"
        ]
        active = self._active_confirmations()

        grouped: dict[int, list[dict[str, Any]]] = {}
        unattributed: list[dict[str, Any]] = []
        for row in active:
            pred_id = row.get("关联预测ID")
            if pred_id is None:
                unattributed.append(row)
            else:
                grouped.setdefault(int(pred_id), []).append(row)

        evidence: list[dict[str, Any]] = []
        reviewed = 0
        correct = 0
        pending = 0
        for pred in predictions:
            pred_id = int(pred["id"])
            entries = grouped.get(pred_id, [])
            if not entries:
                continue
            reviewed += 1
            # 同一复核的重复确认已在写入时幂等；这里再按复核记录去重，保证最多一个有效结论/复核。
            unique_by_review: dict[int, dict[str, Any]] = {}
            for item in entries:
                unique_by_review[int(item["复核记录ID"])] = item
            conclusions = {
                normalize_category(item.get("结论"))
                for item in unique_by_review.values()
            }
            conclusions.discard("")
            original = normalize_category(pred.get("预测分类"))
            if len(conclusions) > 1:
                verdict = "待核对"
                pending += 1
            else:
                effective = next(iter(conclusions), "")
                verdict = "同意原预测" if effective and effective == original else "更正原预测"
                if verdict == "同意原预测":
                    correct += 1
            evidence.append({
                "预测ID": pred_id,
                "预测登记编号": pred.get("登记编号", ""),
                "预测分类": pred.get("预测分类", ""),
                "复核条目": [
                    {
                        "台账ID": item["id"],
                        "复核记录ID": item["复核记录ID"],
                        "复核登记编号": item.get("复核登记编号", ""),
                        "结论": item.get("结论", ""),
                        "复核人": item.get("复核人", ""),
                        "事件时间": item.get("事件时间", ""),
                    }
                    for item in sorted(unique_by_review.values(), key=lambda r: int(r["id"]))
                ],
                "有效结论数": len(unique_by_review),
                "核对结论": verdict,
            })

        total = len(predictions)
        return {
            "total_predictions": total,
            "reviewed_count": reviewed,
            "correct_count": correct,
            "pending_count": pending,
            "unattributed_count": len(unattributed),
            "accuracy": (correct / total) if total else 0.0,
            "review_ratio": (reviewed / total) if total else 0.0,
            "evidence": evidence,
            "unattributed": [
                {
                    "台账ID": row["id"],
                    "复核记录ID": row["复核记录ID"],
                    "复核登记编号": row.get("复核登记编号", ""),
                    "结论": row.get("结论", ""),
                    "事件时间": row.get("事件时间", ""),
                    "来源备注": row.get("来源备注", ""),
                }
                for row in sorted(unattributed, key=lambda r: int(r["id"]))
            ],
        }

    def ledger_for_prediction(self, prediction_id: int) -> list[dict[str, Any]]:
        """回查某一笔预测关联的全部台账事件（含撤回），供周报/抽检追溯。"""
        prediction_id = int(prediction_id)
        return [
            row for row in store.rows(LEDGER_MODULE)
            if row.get("关联预测ID") == prediction_id
        ]

    def ledger_for_review(self, review_id: int) -> list[dict[str, Any]]:
        """回查某一笔复核的全部台账事件，验证人工原处置是否仍在。"""
        review_id = int(review_id)
        return [
            row for row in store.rows(LEDGER_MODULE)
            if int(row.get("复核记录ID")) == review_id
        ]
