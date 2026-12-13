"""Проверки на NumPy без чтения модели или внутренних данных решателя."""

import numpy as np


TOL = 1e-7


def verify(stores, scenario, x, y, claimed, *, require_binary, big_m=None):
    closure = float(np.sum(stores.closure * x))
    savings = float(np.sum(stores.savings * x))
    recovered = float(np.sum(y))
    gross_loss = float(np.sum(stores.revenue * x))
    loss = gross_loss - recovered
    fractionality = float(np.max(np.abs(x - np.rint(x)), initial=0.0))
    physical_switch = float(np.max(y - np.minimum(stores.transfer, scenario.transfer_capacity) * x,
                                   initial=0.0))
    if big_m is None:
        big_m = np.minimum(stores.transfer, scenario.transfer_capacity)
    violations = {
        "x_bounds": float(np.max(np.concatenate((-x, x - 1)), initial=0.0)),
        "y_bounds": float(np.max(np.concatenate((-y, y - stores.transfer)), initial=0.0)),
        "budget_violation": max(0.0, closure - scenario.budget),
        "savings_violation": max(0.0, scenario.required_savings - savings),
        "transfer_violation": max(0.0, recovered - scenario.transfer_capacity),
        "big_m_violation": float(np.max(y - big_m * x, initial=0.0)),
        "integrality_violation": fractionality if require_binary else 0.0,
    }
    max_violation = max(violations.values())
    objective_error = abs(claimed - loss)
    passed = (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.isfinite(claimed)
              and max(max_violation, objective_error) <= TOL)
    return {"spent": closure, "savings": savings, "gross_loss": gross_loss, "recovered": recovered,
            "loss": loss, "max_fractionality": fractionality, **violations,
            "tight_link_violation": physical_switch, "max_violation": max_violation,
            "objective_error": objective_error, "passed": bool(passed)}


def enumerate_small(stores, scenario):
    """Сверка целочисленного оптимума полным перебором 2^12 наборов."""
    n = len(stores.ids)
    masks = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    feasible = (masks @ stores.closure <= scenario.budget) & (masks @ stores.savings >= scenario.required_savings)
    losses = masks @ stores.revenue - np.minimum(masks @ stores.transfer, scenario.transfer_capacity)
    minimum = float(np.min(losses[feasible], initial=np.inf))
    return {"all_subsets": len(masks), "feasible_subsets": int(np.count_nonzero(feasible)),
            "optimal_subsets": int(np.count_nonzero(feasible & (losses == minimum))), "enumerated_loss": minimum}
