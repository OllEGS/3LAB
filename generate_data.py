"""Воспроизводимые данные варианта 18 и вложенная выборка для масштабирования."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SEED = 10023


def stores(rng, count, start):
    revenue = rng.integers(32, 78, count) * 5
    savings = rng.integers(8, 21, count) * 4
    closure = rng.integers(11, 37, count) * 4
    transferable = 5 * np.rint(revenue * rng.uniform(0.17, 0.43, count) / 5).astype(int)
    return [
        {"id": f"T{i:02d}", "revenue": int(v), "savings": int(s),
         "closure_cost": int(c), "transfer_limit": int(r)}
        for i, (v, s, c, r) in enumerate(zip(revenue, savings, closure, transferable), start=start)
    ]


def generate():
    rng = np.random.default_rng(SEED)
    individual = stores(rng, 12, 1)
    scale_sizes = [12, 24, 48, 96]
    return {
        "variant": 18, "student_number": 23, "group_index": 0, "year_code": 26,
        "seed": SEED, "stores": individual, "scale_sizes": scale_sizes, "loose_multiplier": 10000,
        "scenarios": [
            {"name": "base", "budget": 350, "required_savings": 235, "transfer_capacity": 300},
            {"name": "shortage", "budget": 280, "required_savings": 235, "transfer_capacity": 300},
            {"name": "stress", "budget": 280, "required_savings": 255, "transfer_capacity": 170},
        ],
    }, individual + stores(rng, max(scale_sizes) - len(individual), len(individual)+1)


if __name__ == "__main__":
    cases, scale = generate()
    directory = ROOT / "data"
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in (("variant18.json", cases), ("scale_stores.json", scale)):
        path = directory / name
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(path)
