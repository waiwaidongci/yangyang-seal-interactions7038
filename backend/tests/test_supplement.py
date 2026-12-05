"""补测封签协调引擎的规则测试与演练回归测试。

运行：cd backend && /opt/solo2611/python/bin/pytest -q
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.domain.algorithm import FEATURES
from src.domain.fixture import sample_rows
from src.domain.supplement import (
    DEFAULT_RIDGE_ALPHA,
    Coupon,
    CouponStatus,
    Group,
    SupplementCoordinator,
    fit_dual_models,
)
from src.domain.supplement_scenario import (
    READBACK_PATH,
    run_drill,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent


# --------------------------------------------------------------------------- helpers

def make_coupon(cid: str, peel: float | None = 15.0) -> Coupon:
    return Coupon(id=cid, dwell_s=5.0, humidity=50.0, stock_gsm=200.0, true_peel_n=peel)


def make_group(gid: str, label: str) -> Group:
    rows = [
        {"id": f"{gid}-m{i}", "dwell_s": 2.0 + i * 1.5, "humidity": 35.0 + i * 8.0,
         "stock_gsm": 120.0 + i * 40.0, "peel_n": 9.0 + i * 2.5}
        for i in range(4)
    ]
    return Group(id=gid, label=label, measured=rows)


def make_session(coupon_ids=("C0", "C1", "C2"), group_ids=("A", "B")):
    coupons = [make_coupon(cid) for cid in coupon_ids]
    groups = [make_group(gid, f"组{gid}") for gid in group_ids]
    return SupplementCoordinator(coupons, groups)


def patch_predictions(coord: SupplementCoordinator, script: dict[tuple[str, str], tuple[float, float]]) -> None:
    """用脚本化预测替换模型预测：script[(group, coupon)] = (linear, interaction)。"""

    def predictions_for(group_id: str, coupon_id: str):
        linear, interaction = script[(group_id, coupon_id)]
        return linear, interaction, abs(interaction - linear)

    coord.predictions_for = predictions_for  # type: ignore[method-assign]


def record(cid: str = "late-1", peel: float = 12.0) -> dict:
    return {"id": cid, "dwell_s": 6.0, "humidity": 55.0, "stock_gsm": 210.0, "peel_n": peel}


# --------------------------------------------------------------------------- 模型与选片

class TestDualModelsAndSelection:
    def test_fit_matches_original_algorithm_pipelines(self):
        rows = sample_rows()
        train, probe = rows[:60], rows[60:80]
        linear, interaction = fit_dual_models(train, DEFAULT_RIDGE_ALPHA)

        x_train = np.asarray([[r[f] for f in FEATURES] for r in train], dtype=float)
        y_train = np.asarray([r["peel_n"] for r in train], dtype=float)
        ref_linear = make_pipeline(StandardScaler(), Ridge(alpha=DEFAULT_RIDGE_ALPHA)).fit(x_train, y_train)
        ref_inter = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
            Ridge(alpha=DEFAULT_RIDGE_ALPHA),
        ).fit(x_train, y_train)

        x_probe = np.asarray([[r[f] for f in FEATURES] for r in probe], dtype=float)
        assert np.allclose(linear.predict(x_probe), ref_linear.predict(x_probe))
        assert np.allclose(interaction.predict(x_probe), ref_inter.predict(x_probe))

    def test_choose_picks_max_abs_gap_and_matches_direct_ranking(self):
        rows = sample_rows()
        coord = SupplementCoordinator(
            [Coupon.from_row(r) for r in rows[48:]],
            [Group(id="A", label="甲组", measured=[dict(r) for r in rows[:24]])],
        )
        choice = coord.choose("A")
        models = fit_dual_models(coord.groups["A"].measured)
        gaps = []
        for cid, coupon in coord.coupons.items():
            x = np.asarray([[coupon.feature_row()[f] for f in FEATURES]], dtype=float)
            lin = float(models[0].predict(x)[0])
            inter = float(models[1].predict(x)[0])
            gaps.append((abs(inter - lin), cid))
        gaps.sort(key=lambda item: (-item[0], item[1]))
        assert choice.coupon_id == gaps[0][1]
        assert choice.gap_n == pytest.approx(gaps[0][0], rel=1e-12)

    def test_choose_tie_breaks_by_coupon_id(self):
        coord = make_session(("C0", "C1", "C2"), ("A",))
        patch_predictions(coord, {
            ("A", "C0"): (10.0, 20.0),   # gap 10
            ("A", "C1"): (10.0, 20.0),   # gap 10 并列 -> 片号小者
            ("A", "C2"): (0.0, 5.0),     # gap 5
        })
        assert coord.choose("A").coupon_id == "C0"


# --------------------------------------------------------------------------- 同片单

class TestSharedSubmissionDedup:
    def test_simultaneous_same_coupon_opens_single_order(self):
        coord = make_session()
        patch_predictions(coord, {
            ("A", "C0"): (10.0, 25.0), ("A", "C1"): (10.0, 12.0), ("A", "C2"): (10.0, 11.0),
            ("B", "C0"): (11.0, 26.0), ("B", "C1"): (11.0, 13.0), ("B", "C2"): (11.0, 12.0),
        })
        results = coord.submit_simultaneous([("A", None), ("B", None)], at=1)
        (order_a, created_a), (order_b, created_b) = results
        assert created_a is True and created_b is False
        assert order_a.id == order_b.id and len(coord.orders) == 1
        assert order_a.waiters == ["A", "B"]
        assert coord.coupons["C0"].status == CouponStatus.RESERVED
        assert coord.groups["A"].order_id == order_a.id
        assert coord.groups["B"].order_id == order_b.id
        readback = {item["group_id"]: item for item in coord.readback()}
        assert readback["A"]["waiting_coupon_id"] == "C0"
        assert readback["B"]["waiting_coupon_id"] == "C0"
        # 两组用各自模型，对同一片给出各自的两种预测
        assert readback["A"]["predictions"] == {
            "linear_peel_n": 10.0, "interaction_peel_n": 25.0, "gap_n": 15.0}
        assert readback["B"]["predictions"] == {
            "linear_peel_n": 11.0, "interaction_peel_n": 26.0, "gap_n": 15.0}

    def test_repeat_submit_by_same_waiter_does_not_duplicate(self):
        coord = make_session()
        patch_predictions(coord, {
            ("A", "C0"): (1.0, 9.0), ("A", "C1"): (1.0, 2.0), ("A", "C2"): (1.0, 2.0),
            ("B", "C0"): (1.0, 9.0), ("B", "C1"): (1.0, 2.0), ("B", "C2"): (1.0, 2.0),
        })
        order, created = coord.submit("A", "C0")
        assert created is True
        again, created_again = coord.submit("A", "C0")
        assert created_again is False and again.id == order.id
        assert order.waiters == ["A"]


# --------------------------------------------------------------------------- 晚到记录分支

class TestLateRecordRouting:
    def _patched_for_swap_before_start(self, coord):
        # 初始：两组都最看好 C0；晚到后 A 的新模型最看好 C1。
        patch_predictions(coord, {
            ("A", "C0"): (10.0, 20.0), ("A", "C1"): (10.0, 11.0), ("A", "C2"): (10.0, 11.0),
            ("B", "C0"): (10.0, 20.0), ("B", "C1"): (10.0, 11.0), ("B", "C2"): (10.0, 11.0),
        })
        coord.submit_simultaneous([("A", None), ("B", None)], at=1)
        patch_predictions(coord, {
            ("A", "C0"): (10.0, 20.0), ("A", "C1"): (5.0, 18.0), ("A", "C2"): (10.0, 11.0),
            ("B", "C0"): (10.0, 20.0), ("B", "C1"): (10.0, 11.0), ("B", "C2"): (10.0, 11.0),
        })
        coord._refit = lambda group: None  # 测试中以脚本预测代表重拟合后的模型

    def test_swap_before_start_original_continues_with_other_waiter(self):
        coord = make_session()
        self._patched_for_swap_before_start(coord)
        o1 = next(o for o in coord.orders.values() if o.coupon_id == "C0")

        result = coord.arrive_late_record("A", record("late-A1"), at=2)
        assert result["action"] == "swapped_before_start"
        assert result["old_coupon"] == "C0" and result["new_coupon"] == "C1"
        assert result["old_order_continues"] is True and result["returned"] is False
        assert o1.state.value == "open" and o1.waiters == ["B"]
        assert coord.coupons["C0"].status == CouponStatus.RESERVED
        assert coord.returned_coupon_ids == []
        new_order = coord.orders[coord.groups["A"].order_id]
        assert new_order.coupon_id == "C1" and new_order.waiters == ["A"]
        assert any(e["kind"] == "group_swapped_before_start" for e in coord.ledger)
        assert any(e["kind"] == "original_order_continues" for e in coord.ledger)
        assert not any(e["kind"] == "coupon_returned_to_pool" for e in coord.ledger)

        # 原片照拉、测完：实测值只交付仍在等待的乙组。
        coord.start_pull(o1.id, at=3)
        coord.complete_pull(o1.id, measured_peel_n=17.5, at=4)
        assert coord.coupons["C0"].status == CouponStatus.SPENT
        assert all(r["id"] != "C0" for r in coord.groups["A"].measured)
        assert any(r["id"] == "C0" and r["peel_n"] == 17.5 for r in coord.groups["B"].measured)
        assert coord.verify_invariants() == []

    def test_sole_waiter_swap_returns_coupon_to_pool(self):
        coord = make_session()
        # 甲独占 C0 订单；乙闲置。
        patch_predictions(coord, {
            ("A", "C0"): (10.0, 20.0), ("A", "C1"): (10.0, 11.0), ("A", "C2"): (10.0, 11.0),
            ("B", "C0"): (10.0, 11.0), ("B", "C1"): (10.0, 11.0), ("B", "C2"): (10.0, 11.0),
        })
        o0, created = coord.submit("A", "C0")
        assert created and o0.waiters == ["A"]

        patch_predictions(coord, {
            ("A", "C0"): (10.0, 20.0), ("A", "C1"): (5.0, 19.0), ("A", "C2"): (10.0, 11.0),
            ("B", "C0"): (10.0, 11.0), ("B", "C1"): (10.0, 11.0), ("B", "C2"): (10.0, 11.0),
        })
        coord._refit = lambda group: None
        result = coord.arrive_late_record("A", record("late-A2"), at=2)

        assert result["action"] == "swapped_before_start"
        assert result["returned"] is True and result["old_order_continues"] is False
        assert o0.state.value == "cancelled" and o0.waiters == []
        assert coord.coupons["C0"].status == CouponStatus.AVAILABLE
        assert coord.coupons["C0"].return_count == 1
        assert coord.returned_coupon_ids == ["C0"]
        # 退回的片仍在可选池中，且甲的新单落在 C1。
        assert coord.choose("A").coupon_id == "C1"
        assert coord.orders[coord.groups["A"].order_id].coupon_id == "C1"
        assert coord.verify_invariants() == []

    def test_late_record_after_start_blocks_swap_and_both_wait(self):
        coord = make_session()
        patch_predictions(coord, {
            ("A", "C0"): (10.0, 20.0), ("A", "C1"): (10.0, 11.0), ("A", "C2"): (10.0, 11.0),
            ("B", "C0"): (10.0, 20.0), ("B", "C1"): (10.0, 11.0), ("B", "C2"): (10.0, 11.0),
        })
        coord.submit_simultaneous([("A", None), ("B", None)], at=1)
        o1 = next(o for o in coord.orders.values() if o.coupon_id == "C0")
        coord.start_pull(o1.id, at=2)

        # 开拉后晚到记录让 A 的新模型更看好 C1，但不能换片。
        patch_predictions(coord, {
            ("A", "C0"): (10.0, 20.0), ("A", "C1"): (5.0, 18.0), ("A", "C2"): (10.0, 11.0),
            ("B", "C0"): (10.0, 20.0), ("B", "C1"): (10.0, 11.0), ("B", "C2"): (10.0, 11.0),
        })
        coord._refit = lambda group: None
        result = coord.arrive_late_record("A", record("late-A3"), at=3)

        assert result["action"] == "stayed_until_completion"
        assert result["order_id"] == o1.id
        assert coord.groups["A"].order_id == o1.id and coord.groups["B"].order_id == o1.id
        assert o1.waiters == ["A", "B"] and o1.state.value == "pulling"
        assert any(e["kind"] == "swap_blocked_after_start" for e in coord.ledger)

        coord.complete_pull(o1.id, measured_peel_n=21.0, at=4)
        assert coord.coupons["C0"].status == CouponStatus.SPENT
        assert any(r["id"] == "C0" for r in coord.groups["A"].measured)
        assert any(r["id"] == "C0" for r in coord.groups["B"].measured)
        assert coord.groups["A"].order_id is None and coord.groups["B"].order_id is None
        assert coord.verify_invariants() == []


# --------------------------------------------------------------------------- 重试与耗片

class TestPullRetryAccounting:
    def test_retry_and_idempotent_start_consume_coupon_once(self):
        coord = make_session(("C0",))
        patch_predictions(coord, {
            ("A", "C0"): (1.0, 9.0), ("B", "C0"): (1.0, 9.0),
        })
        o, created = coord.submit("A", "C0")
        assert created
        coord.start_pull(o.id, at=1)
        assert o.attempts == 1 and coord.consumed_coupon_ids == ["C0"]
        coord.record_pull_failure(o.id, "读数超时", at=2)
        coord.retry_pull(o.id, at=3)
        assert o.attempts == 2 and coord.consumed_coupon_ids == ["C0"]
        # 重复开拉入口幂等，不新增尝试次数、不新增耗片。
        coord.start_pull(o.id, at=4)
        assert o.attempts == 2 and coord.consumed_coupon_ids == ["C0"]
        coord.complete_pull(o.id, measured_peel_n=13.0, at=5)
        assert o.state.value == "done" and coord.coupons["C0"].status == CouponStatus.SPENT
        assert coord.consumed_coupon_ids == ["C0"]
        assert coord.verify_invariants() == []

    def test_illegal_transitions_raise(self):
        coord = make_session(("C0",))
        patch_predictions(coord, {("A", "C0"): (1.0, 9.0), ("B", "C0"): (1.0, 9.0)})
        o, _ = coord.submit("A", "C0")
        with pytest.raises(ValueError):
            coord.complete_pull(o.id)  # 尚未开拉
        coord.start_pull(o.id)
        coord.complete_pull(o.id)
        with pytest.raises(ValueError):
            coord.retry_pull(o.id)  # 已完成


# --------------------------------------------------------------------------- 端到端确定性演练

class TestDrillScenario:
    def test_drill_report_matches_canonical_readback(self):
        report = run_drill()
        assert report["invariant_violations"] == []
        assert all(item["covered"] for item in report["coverage"])
        readback = {item["group_id"]: item for item in report["readback"]}
        assert set(readback) == {"A", "B"}

        assert readback["A"]["waiting_coupon_id"] == "seal-in-095"
        assert readback["A"]["waiting_order_id"] == "O-005"
        assert readback["A"]["predictions"] == {
            "linear_peel_n": 10.928529,
            "interaction_peel_n": 23.551479,
            "gap_n": 12.622951,
        }
        assert readback["B"]["waiting_coupon_id"] == "seal-in-063"
        assert readback["B"]["waiting_order_id"] == "O-006"
        assert readback["B"]["predictions"] == {
            "linear_peel_n": 15.322067,
            "interaction_peel_n": 25.556623,
            "gap_n": 10.234556,
        }
        assert report["consumed_coupon_ids"] == ["seal-in-051", "seal-in-109", "seal-in-121"]
        assert report["returned_coupon_ids"] == ["seal-in-095"]

        orders = {o["id"]: o for o in report["orders_summary"]}
        assert orders["O-001"]["coupon_id"] == "seal-in-051"
        assert orders["O-001"]["state"] == "done" and orders["O-001"]["attempts"] == 2
        assert orders["O-001"]["waiters"] == ["B"]  # 甲在开拉前已换走
        assert orders["O-002"]["state"] == "cancelled" and orders["O-002"]["waiters"] == []
        assert orders["O-004"]["waiters"] == ["A", "B"]

    def test_drill_is_deterministic(self):
        first = json.dumps(run_drill(), sort_keys=True, ensure_ascii=False)
        second = json.dumps(run_drill(), sort_keys=True, ensure_ascii=False)
        assert first == second

    def test_write_artifacts_creates_readback_json(self, tmp_path, monkeypatch):
        report = run_drill()
        # 重定向产物路径到临时目录，避免测试重复写仓库根文件。
        import src.domain.supplement_scenario as scenario

        rb = tmp_path / "supplement_readback.json"
        tr = tmp_path / "supplement_trace.json"
        monkeypatch.setattr(scenario, "READBACK_PATH", rb)
        monkeypatch.setattr(scenario, "TRACE_PATH", tr)
        path_rb, path_tr = scenario.write_artifacts(report)
        assert path_rb == rb and path_tr == tr
        payload = json.loads(rb.read_text(encoding="utf-8"))
        assert len(payload["readback"]) == 2
        assert all(c["covered"] for c in payload["coverage"])
        assert json.loads(tr.read_text(encoding="utf-8"))["invariant_violations"] == []

    def test_committed_artifact_matches_current_drill(self):
        """仓库根目录的 supplement_readback.json 必须由当前代码确定性生成。"""
        artifact = json.loads(READBACK_PATH.read_text(encoding="utf-8"))
        current = run_drill()
        assert artifact["readback"] == current["readback"]
        assert artifact["consumed_coupon_ids"] == current["consumed_coupon_ids"]
        assert artifact["returned_coupon_ids"] == current["returned_coupon_ids"]
        assert all(c["covered"] for c in artifact["coverage"])
        assert REPO_ROOT == READBACK_PATH.parent


# --------------------------------------------------------------------------- HTTP 回读

class TestSupplementApi:
    @pytest.fixture()
    def client(self):
        # 只挂载补测路由：该路由是纯内存确定性演练，不依赖数据库/Redis。
        # 完整 src.app 在缺少 psycopg_pool 的本地解释器中无法导入（属既有环境依赖，
        # Docker 镜像按 requirements.txt 的 psycopg[binary,pool] 安装）。
        from fastapi import FastAPI

        from src.routes.supplement import router

        app = FastAPI()
        app.include_router(router)
        return TestClient(app)

    def test_readback_endpoint(self, client):
        response = client.get("/api/supplement/readback")
        assert response.status_code == 200
        body = response.json()
        assert [item["group_id"] for item in body["readback"]] == ["A", "B"]
        assert body["readback"][0]["waiting_coupon_id"] == "seal-in-095"
        assert body["readback"][1]["waiting_coupon_id"] == "seal-in-063"
        assert all(item["covered"] for item in body["coverage"])

    def test_drill_endpoint_contains_ledger(self, client):
        response = client.get("/api/supplement/drill")
        assert response.status_code == 200
        body = response.json()
        assert body["invariant_violations"] == []
        assert len(body["ledger"]) >= 20

    def test_router_registered_in_full_app_source(self):
        """app.py 已注册补测路由（静态校验，避免在缺 psycopg_pool 的环境导入整个应用）。"""
        app_source = (BACKEND_DIR / "src" / "app.py").read_text(encoding="utf-8")
        assert "from src.routes import auth, datasets, ops, reviews, runs, supplement" in app_source
        assert "app.include_router(supplement.router)" in app_source
