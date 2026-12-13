"""Решение MILP, проверка, сценарии и эксперименты с LP-релаксацией."""

import argparse
import csv
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import matplotlib
import numpy as np
import scipy

from model import STATUSES, Scenario, as_stores, build, distribute, greedy, load_json, solve
from reporting import plot_scale, write_csv
from verification import TOL, enumerate_small, verify


ROOT = Path(__file__).resolve().parent
REPEATS = 11


@dataclass(frozen=True)
class Run:
    lp: object
    milp: object
    lp_ms: float
    milp_ms: float
    lp_x: np.ndarray
    lp_y: np.ndarray
    ip_x: np.ndarray
    ip_y: np.ndarray
    checks: dict


def decision_vectors(stores, scenario, name, vector):
    n = len(stores.ids)
    x = vector[:n]
    y = distribute(stores, scenario, x, vector[n]) if name == "aggregate" else vector[n:]
    return x, y


def run_pair(stores, scenario, formulation):
    print(f"\n=== {scenario.name}: {formulation.name}, LP ===")
    lp = solve(formulation, relaxed=True)
    print(f"\n=== {scenario.name}: {formulation.name}, MILP ===")
    ip = solve(formulation)
    if lp.status != 0 or ip.status != 0:
        raise RuntimeError(f"{scenario.name}/{formulation.name}: LP {lp.message}; MILP {ip.message}")

    lp_x, lp_y = decision_vectors(stores, scenario, formulation.name, lp.x)
    ip_x, ip_y = decision_vectors(stores, scenario, formulation.name, ip.x)
    checks = {
        "LP": verify(stores, scenario, lp_x, lp_y, lp.fun, require_binary=False, big_m=formulation.big_m),
        "MILP": verify(stores, scenario, ip_x, ip_y, ip.fun, require_binary=True),
    }
    if (not all(check["passed"] for check in checks.values()) or lp.fun > ip.fun + TOL
            or abs(ip.fun - ip.mip_dual_bound) > TOL):
        raise RuntimeError(f"Не пройдена независимая проверка: {scenario.name}/{formulation.name}")

    timing = {True: [], False: []}
    for k in range(REPEATS):
        for relaxed in ((True, False) if k % 2 == 0 else (False, True)):
            start = perf_counter_ns()
            result = solve(formulation, relaxed=relaxed, log=False)
            timing[relaxed].append((perf_counter_ns() - start) / 1e6)
            if result.status != 0 or abs(result.fun - (lp.fun if relaxed else ip.fun)) > TOL:
                raise RuntimeError("Оптимальное значение изменилось при повторном решении")
    return Run(lp, ip, median(timing[True]), median(timing[False]), lp_x, lp_y, ip_x, ip_y, checks)


def gap_percent(lower, upper):
    return 100 * max(0.0, upper - lower) / abs(upper) if abs(upper) > TOL else 0.0


def metrics(formulation, run):
    return {
        "formulation": formulation.name, "variables": len(formulation.objective),
        "rows_excluding_bounds": len(formulation.rhs), "lp_status": STATUSES[run.lp.status],
        "milp_status": STATUSES[run.milp.status], "lp_loss": run.lp.fun, "milp_loss": run.milp.fun,
        "integrality_gap": max(0.0, run.milp.fun - run.lp.fun),
        "integrality_gap_percent": gap_percent(run.lp.fun, run.milp.fun),
        "mip_dual_bound_end": run.milp.mip_dual_bound, "mip_end_gap": run.milp.mip_gap,
        "mip_nodes": run.milp.mip_node_count, "repeats": REPEATS,
        "lp_median_ms": run.lp_ms, "milp_median_ms": run.milp_ms,
    }


def selected(stores, x):
    return ", ".join(item for item, amount in zip(stores.ids, x) if amount > 0.5)


def decisions(stores, scenario, form, run):
    return [{"scenario": scenario.name, "formulation": form.name, "store": key,
             "x_lp": round(float(run.lp_x[i]), 10), "y_lp": round(float(run.lp_y[i]), 10),
             "x_milp": int(np.rint(run.ip_x[i])), "y_milp": round(float(run.ip_y[i]), 10),
             "m_tight": float(min(stores.transfer[i], scenario.transfer_capacity))}
            for i, key in enumerate(stores.ids)]


def comparison_greedy(stores, scenario, run):
    measurements = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        x, y = greedy(stores, scenario)
        measurements.append((perf_counter_ns() - start) / 1e6)
    loss = float(stores.revenue @ x - y.sum())
    check = verify(stores, scenario, x, y, loss, require_binary=True)
    gap = loss - run.milp.fun if check["passed"] else None
    if gap is not None and gap < -TOL:
        raise RuntimeError("Эвристика противоречит заявленному оптимуму")
    return {"scenario": scenario.name, "feasible": check["passed"], "closed": selected(stores, x),
            "spent": check["spent"], "savings": check["savings"], "recovered": check["recovered"],
            "loss": check["loss"] if check["passed"] else None, "gap": gap,
            "gap_percent": 100 * max(0.0, gap) / abs(run.milp.fun) if gap is not None else None,
            "greedy_median_ms": median(measurements), "milp_median_ms": run.milp_ms, "repeats": REPEATS}


def run_lab(data, scale_data, output):
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"Matplotlib {matplotlib.__version__}")
    print("HiGHS: highs-ds for LP, scipy.milp for MILP, presolve=True, threads=1, mip_rel_gap=0")
    params = load_json(data)
    stores = as_stores(params["stores"])
    scenarios = [Scenario(**row) for row in params["scenarios"]]
    scenario_rows, verification, decision_rows, exact, heuristics = [], [], [], [], []
    pairs = {}
    for scenario in scenarios:
        form = build(stores, scenario)
        run = run_pair(stores, scenario, form)
        pairs[scenario.name] = (form, run)
        case = {"scenario": scenario.name, "formulation": form.name}
        check = run.checks["MILP"]
        scenario_rows.append({"scenario": scenario.name, "budget": scenario.budget,
                              "required_savings": scenario.required_savings, "transfer_capacity": scenario.transfer_capacity,
                              "closed": selected(stores, run.ip_x), "spent": check["spent"],
                              "savings": check["savings"], "recovered": check["recovered"],
                              **metrics(form, run)})
        verification.extend({**case, "model": name, "tolerance": TOL, **details}
                            for name, details in run.checks.items())
        decision_rows.extend(decisions(stores, scenario, form, run))
        oracle = enumerate_small(stores, scenario)
        if abs(oracle["enumerated_loss"] - run.milp.fun) > TOL:
            raise RuntimeError(f"Оптимум не совпал с полным перебором: {scenario.name}")
        exact.append({"scenario": scenario.name, **oracle, "milp_loss": run.milp.fun})
        heuristics.append(comparison_greedy(stores, scenario, run))

    base = scenarios[0]
    form_base, run_base = pairs[base.name]
    formulation_rows = [{**metrics(form_base, run_base), "largest_m": float(max(form_base.big_m)),
                         "max_violation_of_tight_link_in_lp": run_base.checks["LP"]["tight_link_violation"]}]
    for name in ("loose", "aggregate"):
        form = build(stores, base, name=name, loose_multiplier=params["loose_multiplier"])
        run = run_pair(stores, base, form)
        if abs(run.milp.fun - run_base.milp.fun) > TOL:
            raise RuntimeError(f"Нарушена эквивалентность MILP: {name}")
        if name == "aggregate" and abs(run.lp.fun - run_base.lp.fun) > TOL:
            raise RuntimeError("Агрегирование изменило границу LP")
        formulation_rows.append({**metrics(form, run),
                                 "largest_m": float(max(form.big_m)) if form.big_m is not None else None,
                                 "max_violation_of_tight_link_in_lp": run.checks["LP"]["tight_link_violation"]})
        decision_rows.extend(decisions(stores, base, form, run))
        verification.extend({"scenario": base.name, "formulation": form.name, "model": label,
                             "tolerance": TOL, **check} for label,check in run.checks.items())

    pool = load_json(scale_data)
    size0 = len(stores.ids)
    scale_rows = []
    for n in params["scale_sizes"]:
        if n == size0:
            model, current = form_base, run_base
        else:
            ratio = n / size0
            scale_scenario = Scenario(f"scale_{n}", base.budget * ratio,
                                      base.required_savings * ratio, base.transfer_capacity * ratio)
            subset = as_stores(pool[:n])
            model = build(subset, scale_scenario)
            current = run_pair(subset, scale_scenario, model)
        scale_rows.append({"stores": n, **metrics(model, current)})
    tables = {"scenarios": scenario_rows, "verification": verification, "decisions": decision_rows,
              "exhaustive_check": exact, "greedy_comparison": heuristics,
              "formulations": formulation_rows, "scale": scale_rows}
    for name, rows in tables.items():
        write_csv(output, name, rows)
    plot_scale(scale_rows, output / "scale.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "variant18.json")
    parser.add_argument("--scale-data", type=Path, default=ROOT / "data" / "scale_stores.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        run_lab(args.data, args.scale_data, args.output)
        return

    # Запись stdout дочернего процесса сохраняет нативный C++ лог решателя.
    log_path = args.output / "highs.log"
    command = [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve()), "--worker",
               "--data", str(args.data.resolve()), "--scale-data", str(args.scale_data.resolve()),
               "--output", str(args.output.resolve())]
    with log_path.open("wb") as stream:
        child = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if child.returncode != 0:
        raise SystemExit(f"Расчёт прерван. Подробности в {log_path}")
    log = log_path.read_text(encoding="utf-8")
    version = re.search(r"Running HiGHS ([\d.]+)", log)
    if not version:
        raise SystemExit(f"Не найдена версия HiGHS в {log_path}")
    runtime = f"{log.splitlines()[0]}\nHiGHS {version.group(1)} (в составе SciPy)\n"
    (args.output / "environment.txt").write_text(runtime, encoding="utf-8")
    with (args.output / "scenarios.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            print(f"{row['scenario']}: {row['closed']}, потери {float(row['milp_loss']):g} тыс. руб./мес.")
    print(f"Результаты: {args.output.resolve()}")


if __name__ == "__main__":
    main()
