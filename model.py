"""Матричное описание MILP, её релаксации и жадный план закрытия."""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeWarning, linprog, milp


TOL = 1e-7
STATUSES = {0: "optimal", 1: "limit_reached", 2: "infeasible", 3: "unbounded", 4: "solver_error"}


@dataclass(frozen=True)
class Stores:
    ids: tuple[str, ...]
    revenue: np.ndarray
    savings: np.ndarray
    closure: np.ndarray
    transfer: np.ndarray


@dataclass(frozen=True)
class Scenario:
    name: str
    budget: float
    required_savings: float
    transfer_capacity: float


@dataclass(frozen=True)
class Formulation:
    name: str
    objective: np.ndarray
    matrix: np.ndarray
    rhs: np.ndarray
    upper: np.ndarray
    integrality: np.ndarray
    big_m: np.ndarray | None


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def as_stores(rows):
    return Stores(tuple(row["id"] for row in rows),
                  np.array([row["revenue"] for row in rows], dtype=float),
                  np.array([row["savings"] for row in rows], dtype=float),
                  np.array([row["closure_cost"] for row in rows], dtype=float),
                  np.array([row["transfer_limit"] for row in rows], dtype=float))


def build(stores: Stores, scenario: Scenario, *, name="tight", loose_multiplier=10000):
    n = len(stores.ids)
    zeros = np.zeros(n)
    ones = np.ones(n)
    tight_m = np.minimum(stores.transfer, scenario.transfer_capacity)
    if name == "aggregate":
        # q = суммарно переведённая в онлайн выручка; q <= sum(M_i*x_i) и q <= H.
        matrix = np.array([np.append(stores.closure, 0), np.append(-stores.savings, 0),
                           np.append(-tight_m, 1)])
        return Formulation(name, np.append(stores.revenue, -1), matrix,
                           np.array([scenario.budget, -scenario.required_savings, 0]),
                           np.append(ones, scenario.transfer_capacity), np.append(ones, 0), None)
    if name == "tight":
        big_m = tight_m
    elif name == "loose":
        big_m = np.full(n, loose_multiplier * np.max(tight_m))
    else:
        raise ValueError(f"Неизвестная формулировка {name}")
    core = np.array([np.r_[stores.closure, zeros], np.r_[-stores.savings, zeros], np.r_[zeros, ones]])
    links = np.hstack((-np.diag(big_m), np.eye(n)))
    return Formulation(name, np.r_[stores.revenue, -ones], np.vstack((core, links)),
                       np.r_[scenario.budget, -scenario.required_savings, scenario.transfer_capacity, zeros],
                       np.r_[ones, stores.transfer], np.r_[ones, zeros], big_m)


def solve(formulation: Formulation, *, relaxed=False, log=True):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Unrecognized options detected:.*'threads'",
                                category=RuntimeWarning)
        warnings.filterwarnings("ignore", message=r"Unrecognized options detected:.*'threads'",
                                category=OptimizeWarning)
        options = {"disp": log, "presolve": True, "threads": 1}
        if relaxed:
            options.update(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)
            bounds = np.column_stack((np.zeros(len(formulation.upper)), formulation.upper))
            return linprog(formulation.objective, A_ub=formulation.matrix, b_ub=formulation.rhs,
                           bounds=bounds, method="highs-ds", options=options)
        return milp(formulation.objective, integrality=formulation.integrality,
                    bounds=Bounds(0, formulation.upper),
                    constraints=LinearConstraint(formulation.matrix, -np.inf, formulation.rhs),
                    options={**options, "mip_rel_gap": 0.0})


def distribute(stores: Stores, scenario: Scenario, plan, recovered):
    """Восстанавливает отдельные y_i из общей переведённой выручки, в порядке ID."""
    room = np.minimum(stores.transfer, scenario.transfer_capacity) * plan
    used_before = np.cumsum(room) - room
    return np.minimum(room, np.maximum(0, recovered - used_before))


def greedy(stores: Stores, scenario: Scenario):
    n = len(stores.ids)
    plan = np.zeros(n)
    remaining_budget = scenario.budget
    achieved_savings = 0.0
    available_transfer = scenario.transfer_capacity
    while achieved_savings < scenario.required_savings:
        candidates = np.flatnonzero((plan == 0) & (stores.closure <= remaining_budget))
        if len(candidates) == 0:
            break
        marginal_loss = stores.revenue[candidates] - np.minimum(stores.transfer[candidates], available_transfer)
        j = candidates[np.argmin(marginal_loss / stores.savings[candidates])]
        plan[j] = 1
        remaining_budget -= stores.closure[j]
        achieved_savings += stores.savings[j]
        available_transfer = max(0, available_transfer - stores.transfer[j])
    recovered = scenario.transfer_capacity - available_transfer
    return plan, distribute(stores, scenario, plan, recovered)
