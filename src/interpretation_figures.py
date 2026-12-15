"""Render figures for the fitted model interpretation."""

from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.evaluation_figures import COLORS


def coefficient_figure(logistic):
    figure = Figure(figsize=(9, 6), layout="constrained")
    ax = figure.subplots()
    rows = sorted(logistic["strongest_positive"] + logistic["strongest_negative"],
                  key=lambda row: row["coefficient"])
    values = [row["coefficient"] for row in rows]
    ax.barh([row["transformed_feature"] for row in rows], values,
            color=[COLORS["logistic_regression"] if value > 0 else "#64748B" for value in values])
    ax.axvline(0, color="#263444", linewidth=0.9)
    ax.set(title="Selected logistic regression transformed-feature coefficients",
           xlabel="Coefficient on the log-odds scale")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    return figure


def contrast_figure(logistic):
    figure = Figure(figsize=(9, 5.2), layout="constrained")
    ax = figure.subplots()
    rows = logistic["categorical_contrasts"][::-1]
    labels = [f"{row['feature']} · {row['category']} vs {row['reference_category']}" for row in rows]
    ratios = [row["odds_ratio"] for row in rows]
    positions = range(len(rows))
    ax.scatter(ratios, positions, color=COLORS["logistic_regression"], s=55, zorder=3)
    ax.axvline(1, color="#64748B", linestyle="--")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.margins(x=0.16)
    for position, ratio in zip(positions, ratios):
        ax.annotate(f"{ratio:.2f}×", (ratio, position), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set(yticks=positions, yticklabels=labels,
           xlabel="Model-implied odds ratio (log scale)")
    figure.suptitle("Within-feature odds ratios · other model inputs held constant")
    ax.grid(axis="x", alpha=0.2, which="both")
    return figure


def tree_figure(tree):
    """Lay out all nodes, with one column per terminal leaf."""
    leaves = tree["leaf_count"]
    figure = Figure(figsize=(max(12, 2 * leaves), 3 + 1.9 * tree["depth"]), layout="constrained")
    ax = figure.subplots()
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    positions = {}
    next_leaf = 0

    def locate(node_id, depth):
        nonlocal next_leaf
        split = nodes[node_id].get("split")
        if split is None:
            x = next_leaf
            next_leaf += 1
        else:
            x = (locate(split["left_node"], depth + 1) + locate(split["right_node"], depth + 1)) / 2
        positions[node_id] = (x, -depth)
        return x

    locate(0, 0)
    for node_id, node in nodes.items():
        x, y = positions[node_id]
        split = node.get("split")
        if split is not None:
            for answer, child in (("Yes", split["left_node"]), ("No", split["right_node"])):
                child_x, child_y = positions[child]
                ax.plot([x, child_x], [y, child_y], color="#64748B", linewidth=1.1)
                ax.text(x + 0.40 * (child_x - x), y - 0.43, answer, ha="center", va="center",
                        fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.8})
        condition = split["left_condition"] if split else "Terminal leaf"
        rate = node["estimated_churn_probability"]
        ax.text(x, y, f"Node {node_id} · {condition}\nn = {node['training_samples']:,}  |  churn {rate:.1%}",
                ha="center", va="center", fontsize=10,
                bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F9E4D6" if split is None else "white",
                      "edgecolor": COLORS["decision_tree"], "linewidth": 1.2})
    ax.set(xlim=(-0.6, leaves - 0.4), ylim=(-tree["depth"] - 0.45, 0.45))
    ax.set_axis_off()
    figure.suptitle("Fitted decision tree · sample counts and churn frequencies from training",
                    fontsize=18)
    return figure


def importance_figure(tree):
    rows = [(name, value) for name, value in tree["aggregated_importance"].items() if value > 0]
    rows.sort(key=lambda row: row[1])
    figure = Figure(figsize=(7.6, max(3.5, 1.5 + 0.42 * len(rows))), layout="constrained")
    ax = figure.subplots()
    bars = ax.barh([name for name, _ in rows], [value for _, value in rows], color=COLORS["decision_tree"])
    ax.bar_label(bars, [f"{value:.1%}" for _, value in rows], padding=5)
    ax.set(title="Decision tree feature importance · aggregated by source feature",
           xlabel="Share of total impurity reduction", xlim=(0, max([value for _, value in rows] + [0.1]) * 1.22))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    return figure


def save_figures(results, figures_dir):
    """Save the four interpretation figures as 300 dpi PNGs and vector PDFs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    logistic, tree = results["logistic_regression"], results["decision_tree"]
    figures = {
        "logistic_coefficients": coefficient_figure(logistic),
        "categorical_odds_ratios": contrast_figure(logistic),
        "fitted_decision_tree": tree_figure(tree),
        "tree_feature_importance": importance_figure(tree),
    }
    filenames = {}
    for name, figure in figures.items():
        filenames[name] = {"png": f"{name}.png", "pdf": f"{name}.pdf"}
        figure.savefig(figures_dir / filenames[name]["png"], dpi=300)
        figure.savefig(figures_dir / filenames[name]["pdf"])
    return filenames
