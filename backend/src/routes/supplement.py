"""补测封签协调的只读回读接口（纯内存确定性演练，不依赖数据库/Redis）。"""
from fastapi import APIRouter

from src.domain.supplement_scenario import run_drill

router = APIRouter(tags=["Supplement"])


@router.get("/api/supplement/readback")
def supplement_readback() -> dict:
    """按组回读：当前等待片与线性/交叉两种模型的预测剥离力。"""
    report = run_drill()
    return {
        "scenario": report["scenario"]["title"],
        "readback": report["readback"],
        "coverage": [
            {"rule": item["rule"], "covered": item["covered"]}
            for item in report["coverage"]
        ],
        "orders_summary": report["orders_summary"],
        "consumed_coupon_ids": report["consumed_coupon_ids"],
        "returned_coupon_ids": report["returned_coupon_ids"],
    }


@router.get("/api/supplement/drill")
def supplement_drill() -> dict:
    """完整演练报告（含事件流水与不变量校验）。"""
    return run_drill()
