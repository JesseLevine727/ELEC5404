"""Simulate Assignment 1, Q3(ii), with optional Gaussian-width sliders.

    python3 Assignmnets/A1/q3_rbf.py --no-show
    python3 Assignmnets/A1/q3_rbf.py --interactive
    python3 Assignmnets/A1/q3_rbf.py --widths 1.5 0.8 --no-show

Requires NumPy and Matplotlib. Sliders require a graphical Matplotlib backend.
"""

import argparse
from pathlib import Path

import numpy as np


CENTRES = np.array([10.0, 20.0])
OUTPUT_WEIGHTS = np.array([-5.0, 10.0])
OUTPUT_BIAS = 2.0


def forward(x, widths):
    """Return Gaussian hidden outputs R and the linear network output y.

    Default widths [1.5, 0.7] give:
    y = 2 - 5 exp(-(x-10)^2 / (2*1.5^2))
          + 10 exp(-(x-20)^2 / (2*0.7^2)).
    """
    x = np.asarray(x, dtype=float)
    widths = np.asarray(widths, dtype=float)
    r = np.exp(-0.5 * ((x[:, None] - CENTRES) / widths) ** 2)
    y = OUTPUT_BIAS + r @ OUTPUT_WEIGHTS
    return r, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs=2, type=float, default=[1.5, 0.7],
                        metavar=("SIGMA1", "SIGMA2"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true", help="Add width sliders")
    mode.add_argument("--no-show", action="store_true", help="Save without opening a window")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".png"))
    args = parser.parse_args()
    widths = np.array(args.widths, dtype=float)
    if not np.all(np.isfinite(widths)) or np.any(widths <= 0):
        parser.error("Gaussian widths must be positive finite numbers.")

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(0, 30, 1501)
    r, y = forward(x, widths)
    fig, (output_ax, hidden_ax) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.10, hspace=0.30)
    fig.suptitle("Q3(ii): RBF network simulation", fontsize=17, fontweight="bold", y=0.98)

    def parameter_label(values):
        return (rf"Centres: $u_1=10$, $u_2=20$    |    Widths: "
                rf"$\sigma_1={values[0]:g}$, $\sigma_2={values[1]:g}$")

    parameter_text = fig.text(0.5, 0.925, parameter_label(widths), ha="center", fontsize=11)
    output_line, = output_ax.plot(x, y, color="#244b8a", linewidth=2.5)
    output_ax.set(title=r"Linear output: $y = 2 - 5R_1 + 10R_2$",
                  ylabel="Network output y", ylim=(-5, 15), xlim=(0, 30))
    output_ax.set_yticks(np.arange(-5, 16, 5))
    output_ax.axhline(OUTPUT_BIAS, color="0.45", linewidth=1, linestyle="--",
                      label="Baseline y = 2")
    output_ax.legend(loc="upper left", fontsize=9)

    hidden_lines = []
    for i, colour in enumerate(["#0072B2", "#D55E00"]):
        line, = hidden_ax.plot(x, r[:, i], color=colour, linewidth=2,
                               label=f"R{i + 1}: centre x = {CENTRES[i]:g}")
        hidden_lines.append(line)
        hidden_ax.axvline(CENTRES[i], color=colour, linewidth=0.8, linestyle=":")
    hidden_ax.axhline(0.5, color="0.6", linewidth=0.8, linestyle=":")
    hidden_ax.set(title="Gaussian hidden outputs before output weighting",
                  xlabel="Input x", ylabel="Gaussian output", ylim=(-0.05, 1.05))
    hidden_ax.legend(loc="upper right", fontsize=9)
    for ax in (output_ax, hidden_ax):
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(np.arange(0, 31, 5))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(f"Saved initial curve: {args.output}")
    print(f"Centres: {CENTRES}; widths: {widths}")
    print(f"Output weights: {OUTPUT_WEIGHTS}; output bias: {OUTPUT_BIAS:g}")
    _, samples = forward([0, 10, 20, 30], widths)
    for xi, yi in zip([0, 10, 20, 30], samples):
        print(f"x={xi:2d}: y={yi:.6f}")

    if args.interactive:
        from matplotlib.widgets import Slider

        fig.subplots_adjust(bottom=0.23)
        sliders = []
        for i in range(2):
            slider_ax = fig.add_axes([0.18, 0.12 - 0.055 * i, 0.65, 0.025])
            slider = Slider(slider_ax, rf"$\sigma_{i + 1}$", 0.1,
                            max(4.0, float(widths[i])), valinit=widths[i], valstep=0.05)
            sliders.append(slider)

        def update(_value):
            current_widths = np.array([slider.val for slider in sliders])
            current_r, current_y = forward(x, current_widths)
            output_line.set_ydata(current_y)
            for i, line in enumerate(hidden_lines):
                line.set_ydata(current_r[:, i])
            parameter_text.set_text(parameter_label(current_widths))
            fig.canvas.draw_idle()

        for slider in sliders:
            slider.on_changed(update)
        fig.text(0.5, 0.015, "Change widths; centres, output weights, and bias stay fixed.",
                 ha="center", fontsize=9)

    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
