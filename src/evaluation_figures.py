"""Render presentation and report figures from held-out evaluation results."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


LABELS = {
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "contract_rule": "Contract rule",
}
COLORS = {
    "logistic_regression": "#246BA2",
    "decision_tree": "#B54B16",
    "contract_rule": "#317A61",
}
REFERENCE_COLOR = "#64748B"


def recall_figure(results):
    figure = Figure(figsize=(7.6, 3.5), layout="constrained")
    ax = figure.subplots()
    outreach = results["outreach"]
    recall = [outreach["realized"][key]["recall"] for key in LABELS]
    recall.append(outreach["theoretical_random"]["expected_recall"])
    bars = ax.barh([*LABELS.values(), "Random (expected)"], recall,
                   color=[*COLORS.values(), REFERENCE_COLOR])
    ax.bar_label(bars, [f"{value:.1%}" for value in recall], padding=6)
    ax.invert_yaxis()
    ax.set(title="Churners identified at the 20% outreach budget",
           xlabel="Share of actual churners identified", xlim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    return figure


def gains_figure(results, gains):
    figure = Figure(figsize=(7.3, 4.8), layout="constrained")
    ax = figure.subplots()
    count = results["held_out"]["customers"]
    churners = results["held_out"]["churners"]
    contacts = np.arange(count + 1)
    fractions = contacts / count
    random_recall = fractions if churners else np.zeros(count + 1)
    ax.plot(fractions, random_recall, "--", color=REFERENCE_COLOR, label="Random (expected)")
    perfect = np.minimum(contacts, churners) / churners if churners else np.zeros(count + 1)
    ax.plot(fractions, perfect, ":", color="#263444", label="Perfect ranking")
    for key, values in gains.items():
        row = results["outreach"]["realized"][key]
        selected = row["customers_selected"]
        if (fractions[selected], values[selected]) != (row["contacted_fraction"], row["recall"]):
            raise ValueError(f"Cumulative gains and budget metrics disagree for {key}.")
        ax.plot(fractions, values, color=COLORS[key], label=LABELS[key], linewidth=2)
        ax.scatter(fractions[selected], values[selected], color=COLORS[key],
                   edgecolors="white", linewidths=0.7, s=48, zorder=4)
    budget = results["outreach"]["theoretical_random"]
    ax.axvline(budget["contacted_fraction"], color=REFERENCE_COLOR, alpha=0.45, linewidth=1)
    ax.set(title=f"Cumulative gains · {budget['customers_selected']:,} contacts at the budget",
           xlabel="Share of customers contacted", ylabel="Share of actual churners identified")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    finish_curve(ax, "lower right")
    return figure


def roc_figure(results, roc):
    figure = Figure(figsize=(6.5, 4.8), layout="constrained")
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], "--", color=REFERENCE_COLOR, label="Chance")
    for key, (fpr, tpr) in roc.items():
        auc = results["default_classification"][key]["roc_auc"]
        ax.plot(fpr, tpr, color=COLORS[key], label=f"{LABELS[key]} (AUC {auc:.3f})", linewidth=2)
    ax.set(title="Held-out ROC curves", xlabel="False-positive rate", ylabel="True-positive rate")
    finish_curve(ax, "lower right")
    return figure


def confusion_figure(results):
    figure = Figure(figsize=(8, 4.2), layout="constrained")
    figure.suptitle("Held-out confusion matrices at default decision rules")
    for ax, key in zip(figure.subplots(1, 2), ("logistic_regression", "decision_tree")):
        matrix = np.asarray(results["default_classification"][key]["confusion_matrix"])
        palette = LinearSegmentedColormap.from_list(key, ["#F6F8FA", COLORS[key]])
        vmax = max(results["held_out"]["non_churners"], results["held_out"]["churners"])
        edges = [-0.5, 0.5, 1.5]
        ax.pcolormesh(edges, edges, matrix, cmap=palette, vmin=0, vmax=vmax)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        for (actual, predicted), value in np.ndenumerate(matrix):
            ax.text(predicted, actual, f"{value:,}", ha="center", va="center",
                    fontsize=14, color="white" if value > 0.60 * vmax else "#17212D")
        ax.set(title=LABELS[key], xlabel="Predicted class", ylabel="Actual class",
               xticks=[0, 1], yticks=[0, 1], xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
    return figure


def calibration_figure(results):
    figure = Figure(figsize=(6.8, 5), layout="constrained")
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], "--", color=REFERENCE_COLOR, label="Perfect calibration")
    for key, row in results["calibration"].items():
        ax.plot([point["mean_probability"] for point in row["bins"]],
                [point["observed_churn_rate"] for point in row["bins"]],
                "o-", color=COLORS[key], linewidth=2,
                label=f"{LABELS[key]} (Brier {row['brier_score']:.3f})")
    ax.set(title="Held-out calibration · ten equal-width bins",
           xlabel="Mean predicted churn probability", ylabel="Observed churn frequency")
    finish_curve(ax, "upper left")
    return figure


def finish_curve(ax, legend_location):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc=legend_location, framealpha=0.95)


def save_figures(results, curves, figures_dir):
    """Save all figures as 300 dpi PNGs and vector PDFs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "outreach_recall": recall_figure(results),
        "cumulative_gains": gains_figure(results, curves["gains"]),
        "roc_curves": roc_figure(results, curves["roc"]),
        "confusion_matrices": confusion_figure(results),
        "calibration_curves": calibration_figure(results),
    }
    filenames = {}
    for name, figure in figures.items():
        png, pdf = f"{name}.png", f"{name}.pdf"
        figure.savefig(figures_dir / png, dpi=300)
        figure.savefig(figures_dir / pdf)
        filenames[name] = {"png": png, "pdf": pdf}
    return filenames
