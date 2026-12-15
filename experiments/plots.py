"""S1 figures from the recorded trials."""

import numpy as np

from delta.config import FIGURES


def write_s1_figures(rows, summary, gate, decision) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    order = ["b0", "b1", "b2", "b3", "b4_linear", "b4_mlp", "b5", "delta", "b6"]
    labels = {
        "b0": "B0 fixed",
        "b1": "B1 DOB",
        "b2": "B2 DOB",
        "b3": "B3 RLS",
        "b4_linear": "B4 linear",
        "b4_mlp": "B4 MLP",
        "b5": "B5 wrench",
        "delta": "Delta",
        "b6": "B6 oracle",
    }
    means = [summary[m]["rmse_b"]["mean"] for m in order]
    los = [summary[m]["rmse_b"]["mean"] - summary[m]["rmse_b"]["lo"] for m in order]
    his = [summary[m]["rmse_b"]["hi"] - summary[m]["rmse_b"]["mean"] for m in order]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(order))
    colors = ["#4c566a"] * len(order)
    colors[order.index("delta")] = "#bf616a" if decision == "NO-GO" else "#2e7d32"
    ax.bar(x, means, color=colors, width=0.72)
    ax.errorbar(x, means, yerr=np.vstack([los, his]), fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_xticks(x, [labels[m] for m in order], rotation=25, ha="right")
    ax.set_ylabel("Stage-B position RMSE (m)")
    ax.set_title(f"S1 after the wrench is removed — {decision}")
    fig.tight_layout()
    fig.savefig(FIGURES / "s1_stage_b_rmse.png")
    fig.savefig(FIGURES / "s1_stage_b_rmse.pdf")
    plt.close(fig)

    means_a = [summary[m]["rmse_a"]["mean"] for m in order]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.bar(x, means_a, color="#5e81ac", width=0.72)
    ax.set_xticks(x, [labels[m] for m in order], rotation=25, ha="right")
    ax.set_ylabel("Stage-A position RMSE (m)")
    ax.set_title("S1 while the constant wrench is applied")
    fig.tight_layout()
    fig.savefig(FIGURES / "s1_stage_a_rmse.png")
    fig.savefig(FIGURES / "s1_stage_a_rmse.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    fw = [summary[m]["false_write_rate"]["mean"] for m in order]
    ax.bar(x, fw, color="#d08770", width=0.72)
    ax.set_xticks(x, [labels[m] for m in order], rotation=25, ha="right")
    ax.set_ylabel("False structured-write rate")
    ax.set_title("Writes of ratio, bias, or delay during S1")
    fig.tight_layout()
    fig.savefig(FIGURES / "s1_false_writes.png")
    fig.savefig(FIGURES / "s1_false_writes.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    drawn = False
    for mode, color in (("b0", "#4c566a"), ("b1", "#5e81ac"), ("delta", "#bf616a"), ("b6", "#2e7d32")):
        path = FIGURES.parent / f"s1_trace_{mode}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        ax.plot(data["x"][:, 0], data["x"][:, 1], color=color, lw=1.2, label=labels[mode])
        if not drawn:
            ax.plot(data["ref"][:, 0], data["ref"][:, 1], color="black", lw=0.8, ls="--", label="reference")
            drawn = True
    if drawn:
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
        ax.set_title(f"S1 trajectory, seed {100}")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURES / "s1_trajectories.png")
        fig.savefig(FIGURES / "s1_trajectories.pdf")
    plt.close(fig)
