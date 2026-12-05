"""补测封签确定性演练：把规格中的每条规则跑成一条可复现的时间线。

数据来自仓库自带的 ``src.domain.fixture.sample_rows``（固定随机种子 554，180 条
``seal-coupon-p02`` 合成观测）。角色分配是固定的：

* 甲组初始实测片：``seal-in-001..024``；
* 乙组初始实测片：``seal-in-025..048``；
* 甲组三条晚到测力记录：``seal-in-072``（第 2 拍）、``seal-in-108``（第 7 拍）、
  ``seal-in-061``（第 12 拍，原单已开拉之后）；
* 其余编号为待测片池。

在该分配下，各组按双模型差值规则的模型驱动选择自然走出（数值已逐拍校验）：

====  ============  ============================================================
拍    事件          结果
====  ============  ============================================================
1     甲、乙同时选片  共同首选 ``seal-in-051`` → 只开一单 O-001，等待者 [甲,乙]
2     甲收到晚到记录   甲改选 ``seal-in-095``；O-001 未开拉，甲退出；乙仍等 051 → O-001 照拉
3-6   O-001 开拉/失败/重试/测完  同片重试 1 次（attempts=2），耗片仍为 1；051 实测值只交付乙
7     甲第二条晚到记录  甲从 O-002(095) 改选 ``seal-in-109``；O-002 只剩甲且已开单未拉 → 095 退回池
8-9   O-003(109) 测完   实测值并入甲组
10    甲、乙再次同时选片 共同首选 ``seal-in-121`` → 只开一单 O-004，等待者 [甲,乙]
11    O-004 开拉
12    甲第三条晚到记录  原片已开拉 → 甲不能换片，甲、乙共等 O-004
13    O-004 测完       121 实测值同时并入甲、乙，供下次选片
14    各组下次选片      甲等退回后重选的 ``seal-in-095``（O-005）；乙等 ``seal-in-063``（O-006）
====  ============  ============================================================

最终按组回读的两种预测以第 14 拍各组最新拟合模型对所等试片的预测为准。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.domain.fixture import sample_rows
from src.domain.supplement import (
    DEFAULT_RIDGE_ALPHA,
    Coupon,
    CouponStatus,
    Group,
    SupplementCoordinator,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
READBACK_PATH = REPO_ROOT / "supplement_readback.json"
TRACE_PATH = REPO_ROOT / "supplement_trace.json"

GROUP_A_INITIAL_IDS = [f"seal-in-{i:03d}" for i in range(1, 25)]
GROUP_B_INITIAL_IDS = [f"seal-in-{i:03d}" for i in range(25, 49)]
LATE_RECORDS_A = [
    ("t2", 2, "seal-in-072", "第一条晚到测力记录：甲重拟合后改选，原共同片 O-001 仍有乙等待"),
    ("t7", 7, "seal-in-108", "第二条晚到测力记录：甲从独占订单 O-002 改选，原片无人等待而退回"),
    ("t12", 12, "seal-in-061", "第三条晚到测力记录：到达时 O-004 已开拉，只能共等测完"),
]

SCENARIO_META: dict[str, Any] = {
    "title": "补测封签双模型选片协调演练",
    "data_source": "backend/src/domain/fixture.py:sample_rows（numpy default_rng seed=554，180 行 seal-coupon-p02 合成观测）",
    "models": {
        "linear": "StandardScaler + Ridge(alpha=0.5)",
        "interaction": "StandardScaler + PolynomialFeatures(degree=2, interaction_only=True, include_bias=False) + Ridge(alpha=0.5)",
        "selection": "argmax |pred_interaction - pred_linear|",
        "alpha": DEFAULT_RIDGE_ALPHA,
    },
    "groups": [
        {"id": "A", "label": "甲组", "initial_measured_ids": GROUP_A_INITIAL_IDS},
        {"id": "B", "label": "乙组", "initial_measured_ids": GROUP_B_INITIAL_IDS},
    ],
    "late_records": [
        {"at_tick": tick, "group": "A", "coupon_id": cid, "note": note}
        for _, tick, cid, note in LATE_RECORDS_A
    ],
    "timeline": [
        {"tick": 1, "event": "甲、乙同一时刻提交各自双模型差值最大片", "expect": "同片只开一单"},
        {"tick": 2, "event": "甲收到晚到记录 seal-in-072 并重拟合", "expect": "甲换片 051→095；O-001 仍有乙，照拉"},
        {"tick": 3, "event": "O-001(seal-in-051) 开拉（第 1 次尝试）", "expect": "消耗 051 一片"},
        {"tick": 4, "event": "O-001 测力记录超时，本次尝试失败", "expect": "订单仍在拉取中"},
        {"tick": 5, "event": "O-001 开拉重试（第 2 次尝试）", "expect": "同片同单，不重复耗片"},
        {"tick": 6, "event": "O-001 测完，peel 取 fixture 真值", "expect": "051 报废；实测值只交付当时等待者乙"},
        {"tick": 7, "event": "甲收到晚到记录 seal-in-108 并重拟合", "expect": "甲从 O-002(095) 改选 109；O-002 无等待者，095 退回池"},
        {"tick": 8, "event": "O-003(seal-in-109) 开拉", "expect": "消耗 109 一片"},
        {"tick": 9, "event": "O-003 测完", "expect": "109 报废；实测值交付甲"},
        {"tick": 10, "event": "甲、乙同一时刻再次提交选片", "expect": "共同首选 121，只开 O-004 一单"},
        {"tick": 11, "event": "O-004(seal-in-121) 开拉", "expect": "消耗 121 一片"},
        {"tick": 12, "event": "甲收到晚到记录 seal-in-061", "expect": "原片已开拉，换片被阻止；甲乙共等 O-004"},
        {"tick": 13, "event": "O-004 测完", "expect": "121 报废；实测值同时并入甲、乙实测集"},
        {"tick": 14, "event": "甲、乙各自用更新后的模型做下次选片并提交", "expect": "最终按组回读等待片与两种预测"},
    ],
}


class ScenarioError(RuntimeError):
    """演练的确定性分支与规格预期不符（通常意味着依赖数值发生变化）。"""


def build_session() -> tuple[SupplementCoordinator, dict[str, Any]]:
    """构造演练会话（尚未发事件），返回协调器与固定数据引用。"""
    rows = sample_rows()
    by_id = {row["id"]: row for row in rows}

    a_initial = [dict(by_id[cid]) for cid in GROUP_A_INITIAL_IDS]
    b_initial = [dict(by_id[cid]) for cid in GROUP_B_INITIAL_IDS]
    late_a1 = dict(by_id["seal-in-072"])
    late_a2 = dict(by_id["seal-in-108"])
    late_a3 = dict(by_id["seal-in-061"])

    role_ids = set(GROUP_A_INITIAL_IDS) | set(GROUP_B_INITIAL_IDS) | {
        "seal-in-072", "seal-in-108", "seal-in-061",
    }
    coupons = [Coupon.from_row(row) for row in rows if row["id"] not in role_ids]

    group_a = Group(id="A", label="甲组", measured=a_initial)
    group_b = Group(id="B", label="乙组", measured=b_initial)
    coordinator = SupplementCoordinator(coupons, [group_a, group_b])

    refs = {
        "by_id": by_id,
        "late_a1": late_a1,
        "late_a2": late_a2,
        "late_a3": late_a3,
    }
    return coordinator, refs


def _coverage_entry(name: str, covered: bool, evidence: Any) -> dict[str, Any]:
    return {"rule": name, "covered": bool(covered), "evidence": _jsonable(evidence)}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def run_drill() -> dict[str, Any]:
    """执行完整确定性时间线，返回可 JSON 序列化的演练报告（含按组回读）。"""
    coord, refs = build_session()
    coverage: list[dict[str, Any]] = []

    def check(name: str, ok: bool, evidence: Any) -> None:
        coverage.append(_coverage_entry(name, ok, evidence))
        if not ok:
            raise ScenarioError(f"规则分支未按预期发生：{name}；证据={_jsonable(evidence)}")

    # 第 1 拍：两组同时提交同一片 -> 只开一单。
    first = coord.submit_simultaneous([("A", None), ("B", None)], at=1)
    (o1, a_created), (o1_again, b_created) = first
    shared_x = o1.coupon_id
    check(
        "两组同时提交同一片只开一单",
        a_created and not b_created and o1.id == o1_again.id and o1.waiters == ["A", "B"],
        {"order": o1.id, "coupon": shared_x, "waiters": o1.waiters,
         "A_created_order": a_created, "B_created_order": b_created},
    )

    # 第 2 拍：甲的晚到记录使甲改选；原单未开拉，甲换片，乙仍等原片 -> 原单照拉。
    r2 = coord.arrive_late_record("A", refs["late_a1"], at=2)
    new_y = r2.get("new_coupon")
    check(
        "晚到记录后尚未开拉即给该组换片",
        r2.get("action") == "swapped_before_start"
        and r2.get("old_coupon") == shared_x and new_y not in (None, shared_x),
        r2,
    )
    check(
        "原片还有组等待就照拉（不退回）",
        r2.get("old_order_continues") is True
        and coord.orders[o1.id].waiters == ["B"]
        and coord.coupons[shared_x].status == CouponStatus.RESERVED,
        {"order": o1.id, "coupon": shared_x, "remaining_waiters": coord.orders[o1.id].waiters},
    )

    # 第 3-6 拍：O-001 开拉、失败、重试、测完；重试不重复耗片。
    coord.start_pull(o1.id, at=3)
    coord.record_pull_failure(o1.id, "测力仪读数超时，本次开拉尝试未取得读数", at=4)
    coord.retry_pull(o1.id, at=5)
    done1 = coord.complete_pull(o1.id, at=6)
    check(
        "开拉重试不重复耗片",
        done1.attempts == 2
        and coord.consumed_coupon_ids.count(shared_x) == 1
        and coord.consumed_coupon_ids == [shared_x],
        {"order": o1.id, "coupon": shared_x, "attempts": done1.attempts,
         "consumed_coupon_ids": list(coord.consumed_coupon_ids)},
    )
    check(
        "换片组不领取原片实测值",
        all(row["id"] != shared_x for row in coord.groups["A"].measured)
        and any(row["id"] == shared_x for row in coord.groups["B"].measured),
        {"A_measured_ids": [r["id"] for r in coord.groups["A"].measured],
         "B_has_shared_result": any(r["id"] == shared_x for r in coord.groups["B"].measured)},
    )

    # 第 7 拍：甲在独占订单 O-002(Y) 上收到第二条晚到记录 -> 改选；无人等 -> 退回 Y。
    o2 = coord.orders[coord.groups["A"].order_id]
    check("甲换片后持有独占订单", o2.coupon_id == new_y and o2.waiters == ["A"],
          {"order": o2.id, "coupon": o2.coupon_id, "waiters": o2.waiters})
    r7 = coord.arrive_late_record("A", refs["late_a2"], at=7)
    new_z = r7.get("new_coupon")
    check(
        "没人等原片才退回试片池",
        r7.get("action") == "swapped_before_start"
        and r7.get("returned") is True
        and r7.get("old_coupon") == new_y
        and coord.orders[r7["old_order"]].state.value == "cancelled"
        and coord.coupons[new_y].status == CouponStatus.AVAILABLE
        and new_y in coord.returned_coupon_ids,
        r7,
    )

    # 第 8-9 拍：甲的新片 Z 开拉并测完。
    o3 = coord.orders[coord.groups["A"].order_id]
    check("退回后改选产生新订单", o3.coupon_id == new_z and o3.waiters == ["A"],
          {"order": o3.id, "coupon": o3.coupon_id})
    coord.start_pull(o3.id, at=8)
    done3 = coord.complete_pull(o3.id, at=9)
    check(
        "独占片测完实测值并入本组",
        done3.state.value == "done"
        and any(row["id"] == new_z for row in coord.groups["A"].measured)
        and coord.coupons[new_z].status == CouponStatus.SPENT,
        {"order": o3.id, "coupon": new_z, "measured_peel_n": done3.measured_peel_n},
    )

    # 第 10 拍：两组再次同时提交同一片 -> 仍只开一单。
    second = coord.submit_simultaneous([("A", None), ("B", None)], at=10)
    (o4, c4_a), (o4_again, c4_b) = second
    shared_v = o4.coupon_id
    check(
        "第二轮同时同片提交仍只开一单",
        c4_a and not c4_b and o4.id == o4_again.id and o4.waiters == ["A", "B"],
        {"order": o4.id, "coupon": shared_v, "waiters": o4.waiters},
    )

    # 第 11-13 拍：先开拉，晚到记录到达后不能换片，两组共等测完并各自吸收实测值。
    coord.start_pull(o4.id, at=11)
    r12 = coord.arrive_late_record("A", refs["late_a3"], at=12)
    check(
        "原片先开拉则两组都等测完（晚到记录不触发换片）",
        r12.get("action") == "stayed_until_completion"
        and r12.get("order_id") == o4.id
        and coord.groups["A"].order_id == o4.id
        and coord.orders[o4.id].waiters == ["A", "B"]
        and coord.orders[o4.id].state.value == "pulling",
        r12,
    )
    done4 = coord.complete_pull(o4.id, at=13)
    check(
        "共等片实测值各自用于下次选片",
        done4.state.value == "done"
        and all(any(row["id"] == shared_v for row in g.measured) for g in coord.groups.values())
        and coord.coupons[shared_v].status == CouponStatus.SPENT
        and coord.groups["A"].order_id is None and coord.groups["B"].order_id is None,
        {"order": o4.id, "coupon": shared_v, "measured_peel_n": done4.measured_peel_n,
         "A_count": len(coord.groups["A"].measured), "B_count": len(coord.groups["B"].measured)},
    )

    # 第 14 拍：各组用更新后的模型做下次选片并提交，形成最终回读状态。
    o5_a, _ = coord.submit("A", None, at=14)
    o5_b, b_joined = coord.submit("B", None, at=14)
    readback = coord.readback()

    violations = coord.verify_invariants()
    if violations:
        raise ScenarioError(f"协议不变量被破坏：{violations}")
    if not all(item["covered"] for item in coverage):
        raise ScenarioError("存在未覆盖的规则分支。")

    snapshot = coord.snapshot()
    report: dict[str, Any] = {
        "scenario": SCENARIO_META,
        "readback": readback,
        "coverage": coverage,
        "orders_summary": [
            {
                "id": o["id"], "coupon_id": o["coupon_id"], "waiters": o["waiters"],
                "state": o["state"], "attempts": o["attempts"],
                "measured_peel_n": o["measured_peel_n"],
            }
            for o in snapshot["orders"]
        ],
        "consumed_coupon_ids": snapshot["consumed_coupon_ids"],
        "returned_coupon_ids": snapshot["returned_coupon_ids"],
        "invariant_violations": violations,
        "ledger": snapshot["ledger"],
        "snapshot": snapshot,
    }
    return report


def render_text(report: dict[str, Any]) -> str:
    """把报告渲染成终端可读的中文回读。"""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("补测封签 · 双模型选片协调演练（确定性时间线，数据源 seed=554）")
    lines.append("=" * 72)
    lines.append("按组回读（当前等待片 + 原有两种模型预测剥离力，单位 N）：")
    for item in report["readback"]:
        p = item["predictions"] or {}
        lines.append(
            f"  · {item['group_label']}（{item['group_id']}）：等 {item['waiting_coupon_id']}"
            f"（订单 {item['waiting_order_id']}，{item['order_state']}）"
        )
        lines.append(
            f"      线性模型预测 = {p.get('linear_peel_n')} N；"
            f"交叉项模型预测 = {p.get('interaction_peel_n')} N；"
            f"差值 = {p.get('gap_n')} N"
        )
        lines.append(f"      本组已拟合实测片 {item['measured_coupon_count']} 片，模型版本 v{item['model_version']}")
    lines.append("")
    lines.append("规则分支覆盖：")
    for cov in report["coverage"]:
        mark = "✓" if cov["covered"] else "✗"
        lines.append(f"  [{mark}] {cov['rule']}")
    lines.append("")
    lines.append("订单流水摘要：")
    for o in report["orders_summary"]:
        lines.append(
            f"  {o['id']} 片={o['coupon_id']} 状态={o['state']} 等待者={','.join(o['waiters'])}"
            f" 开拉尝试={o['attempts']} 实测剥离力={o['measured_peel_n']}"
        )
    lines.append(f"实际耗片（每片仅计一次）：{', '.join(report['consumed_coupon_ids'])}")
    lines.append(f"退回试片池：{', '.join(report['returned_coupon_ids'])}")
    lines.append(f"不变量校验：{'全部通过' if not report['invariant_violations'] else report['invariant_violations']}")
    lines.append("=" * 72)
    return "\n".join(lines)


def write_artifacts(report: dict[str, Any]) -> tuple[Path, Path]:
    READBACK_PATH.write_text(
        json.dumps(
            {
                "scenario": report["scenario"],
                "readback": report["readback"],
                "coverage": report["coverage"],
                "orders_summary": report["orders_summary"],
                "consumed_coupon_ids": report["consumed_coupon_ids"],
                "returned_coupon_ids": report["returned_coupon_ids"],
                "invariant_violations": report["invariant_violations"],
            },
            ensure_ascii=False, indent=2, allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    TRACE_PATH.write_text(
        json.dumps(report["snapshot"], ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return READBACK_PATH, TRACE_PATH


def main() -> int:
    report = run_drill()
    readback_path, trace_path = write_artifacts(report)
    print(render_text(report))
    print(f"\n回读 JSON 已写入：{readback_path}")
    print(f"完整流水 JSON 已写入：{trace_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
