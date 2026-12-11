"""
Exercise 2.3: plot of the different beta schedules.
Left panel: beta_t (log or linear scale), right panel: alpha_bar_t, both over the normalized time t/T.
Usage: python ex02_plot_schedules.py --timesteps 100 --beta_scale linear
"""
import argparse
import torch
import matplotlib.pyplot as plt
from ex02_diffusion import linear_beta_schedule, cosine_beta_schedule, sigmoid_beta_schedule

BETA_START, BETA_END = 0.0001, 0.02  # same values as the linear schedule in ex02_main.py
S_LIMIT = 6.0

# first three slots of a colorblind-safe categorical palette, plus recessive chart chrome
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def get_schedules(timesteps: int):
    """Returns a list of (label, color, betas) tuples, betas with shape [timesteps]."""
    return [
        ("linear", BLUE, linear_beta_schedule(BETA_START, BETA_END, timesteps)),
        ("cosine", ORANGE, cosine_beta_schedule(timesteps)),
        (f"sigmoid ($s_{{limit}}$ = {S_LIMIT:g})", AQUA,
         sigmoid_beta_schedule(BETA_START, BETA_END, timesteps, s_limit=S_LIMIT)),
    ]


def style_axis(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.set_xlim(0, 1)
    ax.set_xlabel("t / T")


def main():
    parser = argparse.ArgumentParser(description="Plot the beta schedules of exercise 2.3")
    parser.add_argument("--timesteps", type=int, default=100, help="number of diffusion steps T (default: 100, as in ex02_main.py)")
    parser.add_argument("--beta_scale", choices=["log", "linear"], default="log", help="y-axis scale of the beta panel (default: log)")
    parser.add_argument("--out", type=str, default=None, help="output file (default: plots/beta_schedules_T<timesteps>_<beta_scale>.png)")
    args = parser.parse_args()
    T = args.timesteps
    out = args.out or f"plots/beta_schedules_T{T}_{args.beta_scale}.png"

    t_norm = torch.arange(1, T + 1) / T  # t = 1, ..., T => betas[0] corresponds to beta_1

    fig, (ax_beta, ax_abar) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    schedules = get_schedules(T)
    for label, color, betas in schedules:
        alphas_bar = torch.cumprod(1 - betas.double(), dim=0)
        ax_beta.plot(t_norm, betas, color=color, linewidth=2, solid_capstyle="round", label=label)
        ax_abar.plot(t_norm, alphas_bar, color=color, linewidth=2, solid_capstyle="round")

    ax_beta.set_yscale(args.beta_scale)
    if args.beta_scale == "linear":
        # zoom in, otherwise the last cosine steps (up to the 0.999 clip) squash the other schedules to the bottom
        y_max = 2 * BETA_END
        ax_beta.set_ylim(0, y_max)
        cosine_betas = schedules[1][2]
        x_exit = t_norm[(cosine_betas > y_max).nonzero()[0]].item()  # where the cosine curve leaves the plot
        ax_beta.annotate(f"cosine continues up to {cosine_betas.max().item():.3f}", xy=(x_exit, y_max),
                         xytext=(x_exit - 0.04, 0.93 * y_max), ha="right", va="center", fontsize=9, color=INK_SECONDARY,
                         arrowprops=dict(arrowstyle="-|>", color=INK_SECONDARY, linewidth=0.8))
    ax_beta.set_ylabel(r"$\beta_t$")
    ax_beta.set_title(rf"Noise variance $\beta_t$ per step ({args.beta_scale} scale)", color=INK, fontsize=11, loc="left")
    ax_abar.set_ylim(0, 1.02)
    ax_abar.set_ylabel(r"$\bar{\alpha}_t$")
    ax_abar.set_title(r"Remaining signal $\bar{\alpha}_t$ (cumulative product of $1-\beta_t$)", color=INK, fontsize=11, loc="left")
    for ax in (ax_beta, ax_abar):
        style_axis(ax)

    fig.suptitle(f"Beta schedules, T = {T}", color=INK, fontsize=12, fontweight="bold")
    fig.legend(*ax_beta.get_legend_handles_labels(), loc="outside lower center", ncol=3,
               frameon=False, fontsize=10, labelcolor=INK_SECONDARY)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Saved plot to {out}")


if __name__ == "__main__":
    main()
