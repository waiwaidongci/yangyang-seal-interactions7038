"""补测封签协调引擎。

场景规则（任务规格）
-------------------
* 补测封签时，试片拉一次就报废；开拉重试不重复耗片。
* 各组用**自己的实测片**拟合**原有两种模型**（``src.domain.algorithm`` 中的
  linear Ridge 与 degree=2 interaction-only 多项式 Ridge，预处理完全一致），
  在待测片中挑选两种模型预测剥离力相差最大的一片。
* 两组同时提交同一片只开一单：订单以试片为键去重，提交者进入同一订单的等待者集合。
* 晚到的测力记录让某组改选时：
  - 原单**尚未开拉**：给该组换片；原片还有其他组等待就照拉；没有等待者才把原片退回试片池。
  - 原片**已经开拉**：不换片，两组都等它测完；实测值各自并入本组实测集，用于下次选片。
* 按组回读：当前等的是哪一片、两种预测各是多少。

本模块只依赖 numpy / scikit-learn 与标准库，不依赖数据库或 HTTP，便于脚本、测试与 API 共用。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.domain.algorithm import FEATURES
from src.domain.numeric import number

#: 与 ``src.domain.contract.Parameters`` 的默认值保持一致。
DEFAULT_RIDGE_ALPHA = 0.5


class CouponStatus(str, Enum):
    AVAILABLE = "available"      # 在待测片池中
    RESERVED = "reserved"        # 已开单、尚未开拉
    PULLING = "pulling"          # 已开拉（试片已上机，拉一次即报废）
    SPENT = "spent"              # 测完，试片报废


class OrderState(str, Enum):
    OPEN = "open"                # 已开单，等待开拉
    PULLING = "pulling"          # 已开拉，等待测力结果
    DONE = "done"                # 测完并已把实测值交付等待组
    CANCELLED = "cancelled"      # 最后一个等待组改选，原片退回


@dataclass
class Coupon:
    id: str
    dwell_s: float
    humidity: float
    stock_gsm: float
    true_peel_n: float | None = None
    status: CouponStatus = CouponStatus.AVAILABLE
    return_count: int = 0

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "Coupon":
        return cls(
            id=str(row["id"]),
            dwell_s=float(row["dwell_s"]),
            humidity=float(row["humidity"]),
            stock_gsm=float(row["stock_gsm"]),
            true_peel_n=(None if row.get("peel_n") is None else float(row["peel_n"])),
        )

    def feature_row(self) -> dict[str, float]:
        return {f: getattr(self, f) for f in FEATURES}


@dataclass
class Choice:
    """一次选片结果：两种模型对候选片的预测及差值。"""

    coupon_id: str
    linear_peel_n: float
    interaction_peel_n: float
    gap_n: float

    def as_dict(self, digits: int = 6) -> dict[str, Any]:
        return {
            "coupon_id": self.coupon_id,
            "linear_peel_n": round(self.linear_peel_n, digits),
            "interaction_peel_n": round(self.interaction_peel_n, digits),
            "gap_n": round(self.gap_n, digits),
        }


@dataclass
class PullOrder:
    id: str
    coupon_id: str
    waiters: list[str]
    state: OrderState = OrderState.OPEN
    attempts: int = 0
    created_tick: int = 0
    started_tick: int | None = None
    finished_tick: int | None = None
    measured_peel_n: float | None = None
    predictions_at_submission: dict[str, dict[str, float]] = field(default_factory=dict)
    note: str | None = None


@dataclass
class Group:
    id: str
    label: str
    measured: list[dict[str, Any]]
    alpha: float = DEFAULT_RIDGE_ALPHA
    order_id: str | None = None
    model_version: int = 0
    last_choice: Choice | None = None
    models: tuple[Any, Any] | None = field(default=None, repr=False)

    def observation_count(self) -> int:
        return len(self.measured)


def fit_dual_models(measured: Iterable[dict[str, Any]], alpha: float = DEFAULT_RIDGE_ALPHA):
    """用一组实测片拟合“原有两种模型”，返回 (linear_pipeline, interaction_pipeline)。

    与 ``algorithm.evaluate`` 中训练侧完全相同的管线：
    线性 = StandardScaler + Ridge(alpha)；
    交叉 = StandardScaler + PolynomialFeatures(degree=2, interaction_only=True) + Ridge(alpha)。
    补测选片是在本组全部实测片上拟合（不做 holdout 切分）。
    """
    rows = list(measured)
    if len(rows) < 2:
        raise ValueError("每组至少需要两片实测片才能拟合两种模型。")
    x = np.asarray([[float(r[f]) for f in FEATURES] for r in rows], dtype=float)
    y = np.asarray([float(r["peel_n"]) for r in rows], dtype=float)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("实测片特征或剥离力含非有限值。")
    linear = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    interaction = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
        Ridge(alpha=alpha),
    )
    linear.fit(x, y)
    interaction.fit(x, y)
    return linear, interaction


def predict_dual(models: tuple[Any, Any], row: dict[str, Any]) -> tuple[float, float]:
    x = np.asarray([[float(row[f]) for f in FEATURES]], dtype=float)
    linear = float(models[0].predict(x)[0])
    interaction = float(models[1].predict(x)[0])
    if not (math.isfinite(linear) and math.isfinite(interaction)):
        raise ValueError("模型预测出现非有限值。")
    return linear, interaction


class SupplementCoordinator:
    """封签补测的开单 / 换片 / 共等 / 重试状态机。

    所有状态变更都写入 ``ledger``；``tick`` 是逻辑时钟，同一 tick 可表示“同时提交”。
    """

    def __init__(
        self,
        coupons: Iterable[Coupon | dict[str, Any]],
        groups: Iterable[Group],
        *,
        alpha: float = DEFAULT_RIDGE_ALPHA,
    ) -> None:
        self.coupons: dict[str, Coupon] = {
            (c.id if isinstance(c, Coupon) else str(c["id"])): (
                c if isinstance(c, Coupon) else Coupon.from_row(c)
            )
            for c in coupons
        }
        self.groups: dict[str, Group] = {}
        for g in groups:
            g.alpha = alpha
            self.groups[g.id] = g
        self.orders: dict[str, PullOrder] = {}
        self.ledger: list[dict[str, Any]] = []
        self.tick = 0
        self._order_seq = 0
        #: 每次首次开拉消耗一片；重试与重复开拉不加入新片。
        self.consumed_coupon_ids: list[str] = []
        self.returned_coupon_ids: list[str] = []
        for g in self.groups.values():
            self._refit(g)
        self._log("session_ready", coupon_count=len(self.coupons), group_ids=list(self.groups))

    # ------------------------------------------------------------------ 基础

    def _log(self, kind: str, **payload: Any) -> dict[str, Any]:
        entry = {"seq": len(self.ledger) + 1, "tick": self.tick, "kind": kind, **payload}
        self.ledger.append(entry)
        return entry

    def advance(self, tick: int | None = None) -> int:
        self.tick = self.tick + 1 if tick is None else tick
        return self.tick

    def _refit(self, group: Group) -> None:
        group.models = fit_dual_models(group.measured, group.alpha)
        group.model_version += 1

    def predictions_for(self, group_id: str, coupon_id: str) -> tuple[float, float, float]:
        g = self.groups[group_id]
        coupon = self.coupons[coupon_id]
        if g.models is None:
            raise RuntimeError(f"组 {group_id} 的模型尚未拟合。")
        linear, interaction = predict_dual(g.models, coupon.feature_row())
        return linear, interaction, abs(interaction - linear)

    def choose(self, group_id: str, *, candidate_ids: list[str] | None = None) -> Choice:
        """按 |p_interaction - p_linear| 最大挑选待测片；并列时按片号字典序确定性取胜。"""
        g = self.groups[group_id]
        if candidate_ids is None:
            candidate_ids = [
                cid for cid, c in self.coupons.items()
                if c.status != CouponStatus.SPENT and c.status != CouponStatus.PULLING
            ]
        ranked: list[tuple[float, str, float, float]] = []
        for cid in candidate_ids:
            linear, interaction, gap = self.predictions_for(group_id, cid)
            ranked.append((gap, cid, linear, interaction))
        if not ranked:
            raise ValueError(f"组 {group_id} 已无可选待测片。")
        ranked.sort(key=lambda item: (-item[0], item[1]))
        gap, cid, linear, interaction = ranked[0]
        choice = Choice(coupon_id=cid, linear_peel_n=linear, interaction_peel_n=interaction, gap_n=gap)
        g.last_choice = choice
        return choice

    def active_order_for_coupon(self, coupon_id: str) -> PullOrder | None:
        for order in self.orders.values():
            if order.coupon_id == coupon_id and order.state in (OrderState.OPEN, OrderState.PULLING):
                return order
        return None

    def _new_order_id(self) -> str:
        self._order_seq += 1
        return f"O-{self._order_seq:03d}"

    # ------------------------------------------------------------------ 提交

    def submit(
        self,
        group_id: str,
        coupon_id: str | None = None,
        *,
        at: int | None = None,
    ) -> tuple[PullOrder, bool]:
        """组提交选片。``coupon_id`` 为 None 时按双模型差值规则自动选片。

        返回 ``(订单, 是否新单)``。同片已有未完成订单时只追加等待者，不再开单。
        """
        if at is not None:
            self.tick = at
        g = self.groups[group_id]
        if coupon_id is None:
            choice = self.choose(group_id)
            coupon_id = choice.coupon_id
            snapshot = choice.as_dict()
        else:
            linear, interaction, gap = self.predictions_for(group_id, coupon_id)
            choice = Choice(coupon_id, linear, interaction, gap)
            g.last_choice = choice
            snapshot = choice.as_dict()

        coupon = self.coupons[coupon_id]
        existing = self.active_order_for_coupon(coupon_id)
        if existing is not None:
            if group_id not in existing.waiters:
                existing.waiters.append(group_id)
            existing.predictions_at_submission.setdefault(group_id, snapshot)
            g.order_id = existing.id
            self._log(
                "submit_joined_order",
                group=group_id, coupon=coupon_id, order=existing.id,
                waiters=list(existing.waiters), created=False,
                predictions=snapshot,
            )
            return existing, False

        order = PullOrder(
            id=self._new_order_id(),
            coupon_id=coupon_id,
            waiters=[group_id],
            state=OrderState.OPEN,
            created_tick=self.tick,
            predictions_at_submission={group_id: snapshot},
        )
        self.orders[order.id] = order
        coupon.status = CouponStatus.RESERVED
        g.order_id = order.id
        self._log(
            "order_opened",
            order=order.id, group=group_id, coupon=coupon_id,
            waiters=list(order.waiters), created=True,
            predictions=snapshot,
        )
        return order, True

    def submit_simultaneous(self, submissions: list[tuple[str, str | None]], *, at: int) -> list[tuple[PullOrder, bool]]:
        """同一逻辑时刻多组提交（“两组同时提交同一片”）。"""
        results = []
        for group_id, coupon_id in submissions:
            results.append(self.submit(group_id, coupon_id, at=at))
        return results

    # ------------------------------------------------------------ 晚到测力记录

    def arrive_late_record(
        self,
        group_id: str,
        record: dict[str, Any],
        *,
        at: int | None = None,
    ) -> dict[str, Any]:
        """一条晚到的测力记录并入该组实测集，重拟合后按规则决定是否改选。"""
        if at is not None:
            self.tick = at
        g = self.groups[group_id]
        record = dict(record)
        record.setdefault("id", f"late-{group_id}-{len(g.measured) + 1:03d}")
        g.measured.append(record)
        self._refit(g)
        self._log(
            "late_record_received",
            group=group_id, record_id=record["id"],
            measured_count=len(g.measured), model_version=g.model_version,
        )

        old_order_id = g.order_id
        if old_order_id is None:
            choice = self.choose(group_id)
            self._log("late_record_idle_reselect", group=group_id, next_choice=choice.as_dict())
            return {"action": "idle_refit", "next_choice": choice.as_dict()}

        old_order = self.orders[old_order_id]
        old_coupon_id = old_order.coupon_id
        choice = self.choose(group_id)
        self._log(
            "reselection_after_late_record",
            group=group_id, order=old_order.id, old_coupon=old_coupon_id,
            new_coupon=choice.coupon_id, new_predictions=choice.as_dict(),
        )

        if choice.coupon_id == old_coupon_id:
            self._log("selection_unchanged", group=group_id, coupon=old_coupon_id)
            return {"action": "unchanged", "order_id": old_order.id, "choice": choice.as_dict()}

        if old_order.state == OrderState.OPEN:
            # 尚未开拉：给该组换片。
            old_order.waiters.remove(group_id)
            g.order_id = None
            self._log(
                "group_swapped_before_start",
                group=group_id, order=old_order.id, coupon=old_coupon_id,
                new_coupon=choice.coupon_id, remaining_waiters=list(old_order.waiters),
            )
            if not old_order.waiters:
                # 没人等才退回原片。
                old_order.state = OrderState.CANCELLED
                coupon = self.coupons[old_coupon_id]
                coupon.status = CouponStatus.AVAILABLE
                coupon.return_count += 1
                self.returned_coupon_ids.append(old_coupon_id)
                self._log(
                    "coupon_returned_to_pool",
                    coupon=old_coupon_id, order=old_order.id,
                    return_count=coupon.return_count,
                )
            else:
                # 原片还有组等：原单照拉，原片不退回。
                self._log(
                    "original_order_continues",
                    order=old_order.id, coupon=old_coupon_id,
                    waiters=list(old_order.waiters),
                )
            new_order, created = self.submit(group_id, choice.coupon_id)
            return {
                "action": "swapped_before_start",
                "old_order": old_order.id, "old_coupon": old_coupon_id,
                "old_order_continues": bool(old_order.waiters),
                "returned": not old_order.waiters,
                "new_order": new_order.id, "new_coupon": choice.coupon_id,
                "new_order_created": created,
                "choice": choice.as_dict(),
            }

        # 原片已经开拉：两组都等它测完，此刻不换片；新模型只用于下次选片。
        self._log(
            "swap_blocked_after_start",
            group=group_id, order=old_order.id, coupon=old_coupon_id,
            state=old_order.state.value, stay_waiters=list(old_order.waiters),
            next_round_choice=choice.as_dict(),
        )
        return {
            "action": "stayed_until_completion",
            "order_id": old_order.id, "coupon": old_coupon_id,
            "next_round_choice": choice.as_dict(),
        }

    # -------------------------------------------------------------- 开拉/复测

    def start_pull(self, order_id: str, *, at: int | None = None) -> PullOrder:
        """开拉订单。重复开拉（含重试触发的重入）不重复耗片。"""
        if at is not None:
            self.tick = at
        order = self.orders[order_id]
        if order.state == OrderState.PULLING:
            self._log("pull_start_idempotent", order=order_id, coupon=order.coupon_id, attempts=order.attempts)
            return order
        if order.state != OrderState.OPEN:
            raise ValueError(f"订单 {order_id} 状态为 {order.state.value}，不能开拉。")
        order.state = OrderState.PULLING
        order.started_tick = self.tick
        order.attempts += 1
        coupon = self.coupons[order.coupon_id]
        coupon.status = CouponStatus.PULLING
        if order.coupon_id not in self.consumed_coupon_ids:
            self.consumed_coupon_ids.append(order.coupon_id)
        self._log(
            "pull_started", order=order_id, coupon=order.coupon_id,
            attempt=order.attempts, waiters=list(order.waiters),
            consumed_coupons=list(self.consumed_coupon_ids),
        )
        return order

    def record_pull_failure(self, order_id: str, reason: str, *, at: int | None = None) -> None:
        """记录一次开拉尝试失败（如测力仪超时），订单仍在拉取中。"""
        if at is not None:
            self.tick = at
        order = self.orders[order_id]
        if order.state != OrderState.PULLING:
            raise ValueError(f"订单 {order_id} 未在拉取中，不能记录拉取失败。")
        self._log(
            "pull_attempt_failed", order=order_id, coupon=order.coupon_id,
            attempt=order.attempts, reason=reason,
        )

    def retry_pull(self, order_id: str, *, at: int | None = None) -> PullOrder:
        """开拉重试：同一订单、同一片，不新增耗片。"""
        if at is not None:
            self.tick = at
        order = self.orders[order_id]
        if order.state != OrderState.PULLING:
            raise ValueError(f"订单 {order_id} 未在拉取中，不能重试。")
        order.attempts += 1
        self._log(
            "pull_retried", order=order_id, coupon=order.coupon_id,
            attempt=order.attempts, consumed_coupon_count=len(self.consumed_coupon_ids),
        )
        return order

    def complete_pull(
        self,
        order_id: str,
        measured_peel_n: float | None = None,
        *,
        at: int | None = None,
    ) -> PullOrder:
        """测完：试片报废，实测值交付给该单所有等待组并各自重拟合。"""
        if at is not None:
            self.tick = at
        order = self.orders[order_id]
        if order.state != OrderState.PULLING:
            raise ValueError(f"订单 {order_id} 状态为 {order.state.value}，不能完成。")
        coupon = self.coupons[order.coupon_id]
        peel = coupon.true_peel_n if measured_peel_n is None else float(measured_peel_n)
        if peel is None:
            raise ValueError(f"试片 {coupon.id} 没有实测剥离力。")
        peel = float(peel)
        order.measured_peel_n = number(peel)
        order.state = OrderState.DONE
        order.finished_tick = self.tick
        coupon.status = CouponStatus.SPENT

        record = {"id": coupon.id, **coupon.feature_row(), "peel_n": peel}
        delivered: list[str] = []
        for gid in list(order.waiters):
            g = self.groups[gid]
            g.measured.append(dict(record))
            self._refit(g)
            g.order_id = None
            delivered.append(gid)
        self._log(
            "pull_completed", order=order_id, coupon=coupon.id,
            measured_peel_n=order.measured_peel_n, attempts=order.attempts,
            waiters=list(order.waiters), delivered_to=delivered,
            consumed_coupon_count=len(self.consumed_coupon_ids),
        )
        return order

    # -------------------------------------------------------------- 回读/校验

    def readback(self) -> list[dict[str, Any]]:
        """按组回读：当前等待的试片与本组两种模型的预测值。"""
        result = []
        for g in self.groups.values():
            entry: dict[str, Any] = {
                "group_id": g.id,
                "group_label": g.label,
                "model_version": g.model_version,
                "measured_coupon_count": g.observation_count(),
                "waiting_order_id": g.order_id,
                "waiting_coupon_id": None,
                "order_state": None,
                "predictions": None,
                "selection_rule": "argmax |p_interaction - p_linear| over unspent coupons",
            }
            if g.order_id is not None:
                order = self.orders[g.order_id]
                coupon_id = order.coupon_id
                linear, interaction, gap = self.predictions_for(g.id, coupon_id)
                entry.update(
                    waiting_coupon_id=coupon_id,
                    order_state=order.state.value,
                    order_attempts=order.attempts,
                    predictions={
                        "linear_peel_n": number(linear),
                        "interaction_peel_n": number(interaction),
                        "gap_n": number(gap),
                    },
                    predictions_at_submission=order.predictions_at_submission.get(g.id),
                )
            result.append(entry)
        return result

    def verify_invariants(self) -> list[str]:
        """返回违例说明列表；空列表表示协议不变量全部成立。"""
        problems: list[str] = []
        for gid, g in self.groups.items():
            if g.order_id is not None:
                order = self.orders.get(g.order_id)
                if order is None:
                    problems.append(f"组 {gid} 指向不存在的订单 {g.order_id}")
                elif gid not in order.waiters:
                    problems.append(f"组 {gid} 的当前订单 {order.id} 等待者中没有该组")
        for oid, order in self.orders.items():
            if len(order.waiters) != len(set(order.waiters)):
                problems.append(f"订单 {oid} 等待者重复")
            coupon = self.coupons[order.coupon_id]
            if order.state == OrderState.PULLING and coupon.status != CouponStatus.PULLING:
                problems.append(f"订单 {oid} 拉取中但试片状态为 {coupon.status.value}")
            if order.state == OrderState.DONE and coupon.status != CouponStatus.SPENT:
                problems.append(f"订单 {oid} 已完成但试片状态为 {coupon.status.value}")
            if order.state == OrderState.CANCELLED:
                returned = any(
                    e["kind"] == "coupon_returned_to_pool"
                    and e.get("order") == oid and e.get("coupon") == order.coupon_id
                    for e in self.ledger
                )
                if not returned:
                    problems.append(f"取消订单 {oid} 缺少退回试片流水")
        # 每张被消耗的试片至多对应一个进入开拉的订单；重试不新增消耗。
        pulled = [o.coupon_id for o in self.orders.values()
                  if o.state in (OrderState.PULLING, OrderState.DONE)]
        if sorted(pulled) != sorted(self.consumed_coupon_ids):
            problems.append("consumed_coupon_ids 与实际开拉订单不一致")
        if len(self.consumed_coupon_ids) != len(set(self.consumed_coupon_ids)):
            problems.append("存在重复耗片记录")
        # 试片当前状态必须与其最近一张订单的状态一致（退回后可被再次选中开单）。
        latest_by_coupon: dict[str, PullOrder] = {}
        for order in self.orders.values():
            latest_by_coupon[order.coupon_id] = order  # 订单按创建顺序入表，后者覆盖
        for cid, coupon in self.coupons.items():
            order = latest_by_coupon.get(cid)
            if order is None:
                if coupon.status != CouponStatus.AVAILABLE:
                    problems.append(f"试片 {cid} 无订单但状态为 {coupon.status.value}")
                continue
            expected = {
                OrderState.OPEN: CouponStatus.RESERVED,
                OrderState.PULLING: CouponStatus.PULLING,
                OrderState.DONE: CouponStatus.SPENT,
                OrderState.CANCELLED: CouponStatus.AVAILABLE,
            }[order.state]
            if coupon.status != expected:
                problems.append(
                    f"试片 {cid} 状态 {coupon.status.value} 与最近订单 {order.id}({order.state.value}) "
                    f"期望 {expected.value} 不一致"
                )
        return problems

    def snapshot(self) -> dict[str, Any]:
        return {
            "rule": "补测封签：每片一拉即废；两组各自拟合原有双模型并选预测差最大片；同片同时提交只开一单；"
                    "晚到记录改选按开拉前后分别换片/共等/退回；重试不重复耗片。",
            "alpha": DEFAULT_RIDGE_ALPHA,
            "features": list(FEATURES),
            "readback": self.readback(),
            "orders": [
                {
                    "id": o.id,
                    "coupon_id": o.coupon_id,
                    "waiters": list(o.waiters),
                    "state": o.state.value,
                    "attempts": o.attempts,
                    "created_tick": o.created_tick,
                    "started_tick": o.started_tick,
                    "finished_tick": o.finished_tick,
                    "measured_peel_n": o.measured_peel_n,
                    "predictions_at_submission": o.predictions_at_submission,
                }
                for o in self.orders.values()
            ],
            "coupons": [
                {"id": c.id, "status": c.status.value, "return_count": c.return_count,
                 "dwell_s": c.dwell_s, "humidity": c.humidity, "stock_gsm": c.stock_gsm,
                 "true_peel_n": c.true_peel_n}
                for c in self.coupons.values()
            ],
            "consumed_coupon_ids": list(self.consumed_coupon_ids),
            "returned_coupon_ids": list(self.returned_coupon_ids),
            "ledger": self.ledger,
            "invariant_violations": self.verify_invariants(),
        }
