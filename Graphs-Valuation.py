import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.patches import Patch

# =========================================================
# 1. FILE PATHS
# =========================================================

data_path = "/Users/rubenrodrigues/Desktop/Thesis/Validation of Design Requirements for a Generative AI–Based Financial Decision-Support System (Respostas).xlsx"
base_output_dir = "/Users/rubenrodrigues/Desktop/Thesis"
figures_dir = os.path.join(base_output_dir, "Figures")

os.makedirs(figures_dir, exist_ok=True)
print(f"Figures will be saved to: {figures_dir}")

# =========================================================
# 2. LOAD DATA
# =========================================================

df = pd.read_excel(data_path)

# =========================================================
# 3. STYLE SETTINGS
# =========================================================

colors = ["#10df71", "#6c757b", "#30353b"]

dimension_colors = {
    "Pertinence": colors[0],
    "Utility": colors[1],
    "Completeness": colors[2],
}

plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11

# =========================================================
# 4. COLUMN DEFINITIONS
# =========================================================

fr_cols = {
    "FR1": ["FR1.1 Pertinence", "FR1.2 Utility", "FR1.3 Completeness"],
    "FR2": ["FR2.1 Pertinence", "FR2.2 Utility", "FR2.3 Completeness"],
    "FR3": ["FR3.1 Pertinence", "FR3.2 Utility", "FR3.3 Completeness"],
    "FR4": ["FR4.1 Pertinence", "FR4.2 Utility", "FR4.3 Completeness"],
}

nfr_cols = {
    "NFR1": ["NFR1.1 Pertinence", "NFR1.2 Utility", "NFR1.3 Completeness"],
    "NFR2": ["NFR2.1 Pertinence", "NFR2.2 Utility", "NFR2.3 Completeness"],
    "NFR3": ["NFR3.1 Pertinence", "NFR3.2 Utility", "NFR3.3 Completeness"],
    "NFR4": ["NFR4.1 Pertinence", "NFR4.2 Utility", "NFR4.3 Completeness"],
}

requirement_labels = {
    "FR1": "FR1\nClear explanations",
    "FR2": "FR2\nLiteracy adaptation",
    "FR3": "FR3\nReflective engagement",
    "FR4": "FR4\nComparison & trade-offs",
    "NFR1": "NFR1\nUncertainty",
    "NFR2": "NFR2\nNon-anthropomorphic",
    "NFR3": "NFR3\nAccessibility",
    "NFR4": "NFR4\nOverreliance control",
}

# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def save_figure(filename):
    path = os.path.join(figures_dir, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def add_bar_labels(ax, values, decimals=2):
    for bar, value in zip(ax.patches, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.03,
            f"{value:.{decimals}f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold"
        )


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def mean_for_requirement(cols):
    return df[cols].mean(axis=1).mean()


def build_dimension_df(requirement_columns):
    rows = []

    for req, cols in requirement_columns.items():
        for col in cols:
            dimension = col.split(" ", 1)[1]
            rows.append({
                "Requirement": req,
                "Label": requirement_labels[req],
                "Dimension": dimension,
                "Mean Score": df[col].mean()
            })

    return pd.DataFrame(rows)


def plot_grouped_dimension_chart(pivot_df, labels, title, filename):
    plt.figure(figsize=(10, 5))
    ax = plt.gca()

    x = np.arange(len(pivot_df.index))
    width = 0.24

    for i, dimension in enumerate(["Pertinence", "Utility", "Completeness"]):
        values = pivot_df[dimension].values
        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=dimension,
            color=dimension_colors[dimension],
            edgecolor=colors[2],
            linewidth=0.8
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.03,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold"
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(1, 5)
    ax.set_ylabel("Average Likert Score", fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.legend(title="Dimension", loc="lower right")

    clean_axis(ax)
    save_figure(filename)

# =========================================================
# 6. COMPUTE SCORES
# =========================================================

fr_means = {req: mean_for_requirement(cols) for req, cols in fr_cols.items()}
nfr_means = {req: mean_for_requirement(cols) for req, cols in nfr_cols.items()}

all_means = {**fr_means, **nfr_means}

functional_average = np.mean(list(fr_means.values()))
non_functional_average = np.mean(list(nfr_means.values()))
overall_framework_average = np.mean(list(all_means.values()))

summary_df = pd.DataFrame({
    "Requirement": list(all_means.keys()),
    "Mean Score": list(all_means.values())
})

summary_df["Label"] = summary_df["Requirement"].map(requirement_labels)
summary_df["Type"] = summary_df["Requirement"].apply(
    lambda x: "Functional" if x.startswith("FR") else "Non-functional"
)

summary_path = os.path.join(figures_dir, "Requirement_Mean_Scores.csv")
summary_df.to_csv(summary_path, index=False)
print("Saved: Requirement_Mean_Scores.csv")

print("\n=== SUMMARY ===")
print(f"Overall requirement framework average: {overall_framework_average:.2f}")
print(f"Functional requirements average: {functional_average:.2f}")
print(f"Non-functional requirements average: {non_functional_average:.2f}")
print(summary_df[["Requirement", "Mean Score", "Type"]])

# =========================================================
# FIGURE 4.1 — OVERALL REQUIREMENT FRAMEWORK COMPLETENESS
# =========================================================

plt.figure(figsize=(6, 4))
ax = plt.gca()

ax.bar(
    ["Overall framework"],
    [overall_framework_average],
    color=colors[0],
    edgecolor=colors[2],
    linewidth=1
)

ax.set_ylim(1, 5)
ax.set_ylabel("Average Likert Score", fontweight="bold")
ax.set_title("Overall Requirement Framework Completeness", fontweight="bold")
clean_axis(ax)
add_bar_labels(ax, [overall_framework_average])

save_figure("Figure_4.1_Overall_Requirement_Framework_Completeness.png")

# =========================================================
# FIGURE 4.2 — COMPARATIVE MEAN SCORES BY REQUIREMENT
# =========================================================

plt.figure(figsize=(11, 5))
ax = plt.gca()

bar_colors = [
    colors[0] if req.startswith("FR") else colors[1]
    for req in summary_df["Requirement"]
]

ax.bar(
    summary_df["Label"],
    summary_df["Mean Score"],
    color=bar_colors,
    edgecolor=colors[2],
    linewidth=0.8
)

ax.set_ylim(1, 5)
ax.set_ylabel("Average Likert Score", fontweight="bold")
ax.set_title("Mean Evaluation Scores by Requirement", fontweight="bold")
clean_axis(ax)
add_bar_labels(ax, summary_df["Mean Score"].values)

legend_items = [
    Patch(facecolor=colors[0], edgecolor=colors[2], label="Functional requirements"),
    Patch(facecolor=colors[1], edgecolor=colors[2], label="Non-functional requirements")
]
ax.legend(handles=legend_items, loc="lower right")

save_figure("Figure_4.2_Comparative_Mean_Scores_By_Requirement.png")

# =========================================================
# FIGURE 4.3 — FUNCTIONAL REQUIREMENTS BY DIMENSION
# =========================================================

functional_dimension_df = build_dimension_df(fr_cols)

pivot_fr = functional_dimension_df.pivot(
    index="Requirement",
    columns="Dimension",
    values="Mean Score"
).reindex(["FR1", "FR2", "FR3", "FR4"])

pivot_fr = pivot_fr[["Pertinence", "Utility", "Completeness"]]

plot_grouped_dimension_chart(
    pivot_df=pivot_fr,
    labels=[
        "FR1\nClear explanations",
        "FR2\nLiteracy adaptation",
        "FR3\nReflective engagement",
        "FR4\nComparison & trade-offs"
    ],
    title="Functional Requirements Evaluation by Dimension",
    filename="Figure_4.3_Functional_Requirements_By_Dimension.png"
)

# =========================================================
# FIGURE 4.4 — NON-FUNCTIONAL REQUIREMENTS BY DIMENSION
# =========================================================

non_functional_dimension_df = build_dimension_df(nfr_cols)

pivot_nfr = non_functional_dimension_df.pivot(
    index="Requirement",
    columns="Dimension",
    values="Mean Score"
).reindex(["NFR1", "NFR2", "NFR3", "NFR4"])

pivot_nfr = pivot_nfr[["Pertinence", "Utility", "Completeness"]]

plot_grouped_dimension_chart(
    pivot_df=pivot_nfr,
    labels=[
        "NFR1\nUncertainty",
        "NFR2\nNon-anthropomorphic",
        "NFR3\nAccessibility",
        "NFR4\nOverreliance control"
    ],
    title="Non-Functional Requirements Evaluation by Dimension",
    filename="Figure_4.4_Non_Functional_Requirements_By_Dimension.png"
)

# =========================================================
# FIGURE 4.5 — FUNCTIONAL VS NON-FUNCTIONAL COMPARISON
# =========================================================

plt.figure(figsize=(7, 5))
ax = plt.gca()

comparison_labels = ["Functional\nrequirements", "Non-functional\nrequirements"]
comparison_values = [functional_average, non_functional_average]

ax.bar(
    comparison_labels,
    comparison_values,
    color=[colors[0], colors[1]],
    edgecolor=colors[2],
    linewidth=1
)

ax.set_ylim(1, 5)
ax.set_ylabel("Average Likert Score", fontweight="bold")
ax.set_title("Functional vs Non-Functional Requirement Scores", fontweight="bold")
clean_axis(ax)
add_bar_labels(ax, comparison_values)

save_figure("Figure_4.5_Functional_vs_Non_Functional_Comparison.png")

print("\nAll updated figures generated successfully.")