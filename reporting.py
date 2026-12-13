"""Сохранение таблиц и графиков экспериментальной части."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_csv(directory: Path, name: str, rows: list[dict]):
    with (directory / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_scale(rows, path: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "black"})
    sizes = [row["stores"] for row in rows]
    fig, (runtime, gap) = plt.subplots(1, 2, figsize=(9.0, 3.45))
    runtime.plot(sizes, [row["milp_median_ms"] for row in rows], marker="o",
                 color="#256462", linewidth=2, label="MILP")
    runtime.plot(sizes, [row["lp_median_ms"] for row in rows], marker="s",
                 color="#945323", linewidth=2, label="LP")
    runtime.set_ylabel("Медиана, мс")
    runtime.set_title("Время расчёта", loc="left", weight="bold")
    runtime.legend(frameon=False, loc="upper left")
    gap.plot(sizes, [row["integrality_gap_percent"] for row in rows], marker="o", color="#256462",
             linewidth=2, label="Интегральный зазор")
    gap.plot(sizes, [100 * row["mip_end_gap"] for row in rows], marker="s", color="#945323",
             linestyle="--", linewidth=1.6, label="Зазор HiGHS на выходе")
    gap.set_ylabel("Зазор, %")
    gap.set_title("Изменение зазора", loc="left", weight="bold")
    gap.legend(frameon=False, loc="upper right")
    for ax in (runtime, gap):
        ax.set_xticks(sizes)
        ax.set_xlabel("Число точек")
        ax.grid(axis="y", color="#dfe4e4", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9da4a5")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(path, dpi=185, facecolor="white")
    plt.close(fig)
