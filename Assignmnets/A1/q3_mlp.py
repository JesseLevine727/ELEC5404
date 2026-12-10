"""Plot Assignment 1, Q3(i), with optional sliders for the input weights.

    python3 Assignmnets/A1/q3_mlp.py --no-show
    python3 Assignmnets/A1/q3_mlp.py --interactive
    python3 Assignmnets/A1/q3_mlp.py --weights 4 1 2 --no-show

Requires NumPy and Matplotlib. Sliders require a graphical Matplotlib backend.
"""

import argparse
from pathlib import Path

import numpy as np


CENTRES = np.array([-7.0, 5.0, 15.0])
OUTPUT_WEIGHTS = np.array([-2.0, 6.0, -1.0])
OUTPUT_BIAS = 0.5


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def forward(x, input_weights):
    """Return the three hidden outputs and the linear network output.

    Biases = -input_weights * CENTRES, keeping transition centres fixed.
    With weights [3, 1, 2], biases are [21, -5, -30].
    """
    biases = -input_weights * CENTRES
    a = x[:, None] * input_weights + biases
    z = sigmoid(a)
    y = OUTPUT_BIAS + z @ OUTPUT_WEIGHTS
    return z, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs=3, type=float, default=[3, 1, 2],
                        metavar=("W11", "W21", "W31"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true", help="Add weight sliders")
    mode.add_argument("--no-show", action="store_true", help="Save without opening a window")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".png"))
    args = parser.parse_args()
    weights = np.array(args.weights, dtype=float)
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        parser.error("Input weights must be positive finite numbers.")

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(-15, 25, 1601)
    z, y = forward(x, weights)
    fig, (output_ax, hidden_ax) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.10, hspace=0.30)
    fig.suptitle("Q3(i): MLP simulation", fontsize=17, fontweight="bold", y=0.98)

    def equation_label(values):
        b = -values * CENTRES
        terms = [f"sigmoid({w:g}x{bias:+g})" for w, bias in zip(values, b)]
        return f"y(x) = 0.5 - 2 {terms[0]} + 6 {terms[1]} - {terms[2]}"

    equation_text = fig.text(0.5, 0.925, equation_label(weights), ha="center", fontsize=10)
    output_line, = output_ax.plot(x, y, color="#244b8a", linewidth=2.5)
    output_ax.set(title="Linear output: y = 0.5 - 2 z1 + 6 z2 - z3",
                  ylabel="Network output y", ylim=(-2, 5), xlim=(-15, 25))

    # These horizontal guides are estimated plateau levels, not sampled target data.
    for level in [0.5, -1.5, 4.5, 3.5]:
        output_ax.axhline(level, color="0.65", linewidth=0.8, linestyle=":")

    colours = ["#0072B2", "#D55E00", "#009E73"]
    hidden_lines = []
    for i, colour in enumerate(colours):
        line, = hidden_ax.plot(x, z[:, i], color=colour, linewidth=2,
                               label=f"z{i + 1}: centre x = {CENTRES[i]:g}")
        hidden_lines.append(line)
        hidden_ax.axvline(CENTRES[i], color=colour, linewidth=0.8, linestyle=":")
    hidden_ax.set(title="Hidden neuron outputs before output weighting",
                  xlabel="Input x", ylabel="Sigmoid output", ylim=(-0.05, 1.05))
    hidden_ax.legend(loc="lower right", fontsize=9)
    for ax in (output_ax, hidden_ax):
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(np.arange(-15, 26, 5))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(f"Saved initial curve: {args.output}")
    print(f"Input weights: {weights}; hidden biases: {-weights * CENTRES}")

    if args.interactive:
        from matplotlib.widgets import Slider

        fig.subplots_adjust(bottom=0.28)
        sliders = []
        for i in range(3):
            slider_ax = fig.add_axes([0.18, 0.17 - 0.055 * i, 0.65, 0.025])
            slider = Slider(slider_ax, f"w{i + 1}1", 0.1,
                            max(8.0, float(weights[i])), valinit=weights[i], valstep=0.1)
            sliders.append(slider)

        def update(_value):
            current_weights = np.array([slider.val for slider in sliders])
            current_z, current_y = forward(x, current_weights)
            output_line.set_ydata(current_y)
            for i, line in enumerate(hidden_lines):
                line.set_ydata(current_z[:, i])
            equation_text.set_text(equation_label(current_weights))
            fig.canvas.draw_idle()

        for slider in sliders:
            slider.on_changed(update)
        fig.text(0.5, 0.015, "Biases adjust automatically to keep centres at -7, 5, 15.",
                 ha="center", fontsize=9)

    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
