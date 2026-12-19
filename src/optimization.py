"""Solve PyPSA networks robustly with HiGHS."""
from __future__ import annotations
import logging
from .config import SOLVER_NAME

logger = logging.getLogger("PyPSA-Kosovo")

def optimize_network(network, *, label: str):
    logger.info("Optimizing %s with %s...", label, SOLVER_NAME)
    result = network.optimize(solver_name=SOLVER_NAME)

    status = None
    condition = None
    if isinstance(result, tuple):
        if len(result) > 0:
            status = str(result[0]).lower()
        if len(result) > 1:
            condition = str(result[1]).lower()
    else:
        status = str(result).lower()

    good_status = status is None or any(x in status for x in ("ok", "optimal"))
    good_condition = condition is None or "optimal" in condition
    if not (good_status and good_condition):
        raise RuntimeError(
            f"Optimization failed for {label}. Solver result={result!r}. "
            "Check the corresponding pre_solve_feasibility CSV."
        )

    logger.info("Optimization completed: %s -> %s", label, result)
    return result
