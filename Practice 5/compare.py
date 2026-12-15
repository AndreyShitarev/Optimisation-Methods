import argparse

import numpy as np

import optimizer as OPT
from demo import grid, plot_convergence, plot_surface, plt
from functions import get_function
from run import run_once

MODES = [("hybrid", "Гибрид"), ("ants", "Муравьи"), ("grid", "Сгущение")]


def contour(tf, result, x1, x2, z):
    fig, ax = plt.subplots(figsize=(6.9, 5.5))
    levels = np.log10(np.maximum(z - tf.f_star, 0) + 1e-9)
    surface = ax.contourf(x1, x2, levels, levels=36, cmap="viridis")
    fig.colorbar(surface, ax=ax, label="lg(f - f* + 1e-9)")
    for (nfe, label, points), color in zip(
        result["snapshots"], ("#ffd166", "#ff796e", "#98e9ff")
    ):
        ax.scatter(*points.T, s=17, c=color, edgecolors="black",
                   linewidths=0.25, label=f"{label} (NFE={nfe})")
    ax.plot(*result["path"].T, "w.-", lw=1.2, label="Лучшие точки по ходу поиска")
    ax.plot(*result["x"], "rx", ms=10, mew=2, label="Найденный минимум")
    ax.set(xlabel="x1", ylabel="x2", title="Линии уровня и ход поиска")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig("img/contour.png", dpi=160)
    plt.close(fig)


def boxplot(errors, labels, threshold):
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.boxplot(errors)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(np.log10(threshold), color="tab:red", ls="--", label="Порог успеха")
    ax.set(ylabel="lg нормированной ошибки", title="Сравнение трех режимов")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig("img/boxplot.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--func", default="michalewicz")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--nfe", type=int, default=10_000)
    args = parser.parse_args()
    tf = get_function(args.func)
    errors = []
    original_mode = OPT.DEFAULTS["mode"]

    try:
        for mode, label in MODES:
            OPT.DEFAULTS["mode"] = mode
            run_once(tf, 0, args.nfe)
            rows = []
            for seed in range(1, args.runs + 1):
                row, result = run_once(tf, seed, args.nfe)
                rows.append(row)
                if mode == "hybrid" and seed == 1:
                    sample, sample_result = row, result

            values = [row["f"] for row in rows]
            log_errors = np.log10(np.maximum([row["e"] for row in rows], 1e-12))
            errors.append(log_errors)
            print(label, sum(row["success"] for row in rows), min(values),
                  np.median(values), max(values), np.median(log_errors),
                  np.mean([row["time_s"] for row in rows]),
                  np.mean([row["nfe"] for row in rows]), sep=" | ")
    finally:
        OPT.DEFAULTS["mode"] = original_mode

    print(sample)
    x1, x2, z = grid(tf)
    contour(tf, sample_result, x1, x2, z)
    plot_convergence(tf, sample_result)
    plot_surface(x1, x2, z, tf)
    boxplot(errors, [label for _, label in MODES], tf.eps)


if __name__ == "__main__":
    main()
