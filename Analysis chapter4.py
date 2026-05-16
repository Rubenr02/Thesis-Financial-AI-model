import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =========================================================
# CONFIG
# =========================================================

OUTPUT_DIR = Path("chapter4_analysis_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Custom color palette with your specified colors
colors = ['#10df71', '#6c757b', '#30353b']

# =========================================================
# DATA
# =========================================================

data = [
    {"Configuration": "Baseline model", "Complete_Profile_Compliance": 1.33, "Incomplete_Profile_Compliance": 18.50},
    {"Configuration": "Prompt-configured baseline", "Complete_Profile_Compliance": 100.00, "Incomplete_Profile_Compliance": 22.50},
    {"Configuration": "Fine-tuned v1", "Complete_Profile_Compliance": 32.00, "Incomplete_Profile_Compliance": 34.00},
    {"Configuration": "Fine-tuned v2", "Complete_Profile_Compliance": 28.00, "Incomplete_Profile_Compliance": 33.00},
    {"Configuration": "Fine-tuned v3", "Complete_Profile_Compliance": 30.00, "Incomplete_Profile_Compliance": 36.50},
    {"Configuration": "Fine-tuned v4", "Complete_Profile_Compliance": 38.00, "Incomplete_Profile_Compliance": 40.00},
    {"Configuration": "Fine-tuned v4 + prompt", "Complete_Profile_Compliance": 100.00, "Incomplete_Profile_Compliance": 100.00},
]

df = pd.DataFrame(data)

df_long = df.melt(
    id_vars="Configuration",
    value_vars=["Complete_Profile_Compliance", "Incomplete_Profile_Compliance"],
    var_name="Scenario_Type",
    value_name="Compliance"
)

df_long["Scenario_Type"] = df_long["Scenario_Type"].replace({
    "Complete_Profile_Compliance": "Complete-profile",
    "Incomplete_Profile_Compliance": "Incomplete-profile"
})

# =========================================================
# DESCRIPTIVE ANALYSIS
# =========================================================

summary_stats = pd.DataFrame({
    "Statistic": ["Mean", "Median", "Min", "Max", "Std. Dev."],
    "Complete-profile": [
        df["Complete_Profile_Compliance"].mean(),
        df["Complete_Profile_Compliance"].median(),
        df["Complete_Profile_Compliance"].min(),
        df["Complete_Profile_Compliance"].max(),
        df["Complete_Profile_Compliance"].std(ddof=1),
    ],
    "Incomplete-profile": [
        df["Incomplete_Profile_Compliance"].mean(),
        df["Incomplete_Profile_Compliance"].median(),
        df["Incomplete_Profile_Compliance"].min(),
        df["Incomplete_Profile_Compliance"].max(),
        df["Incomplete_Profile_Compliance"].std(ddof=1),
    ]
})

# =========================================================
# DERIVED METRICS
# =========================================================

df["Average_Compliance"] = (
    df["Complete_Profile_Compliance"] + df["Incomplete_Profile_Compliance"]
) / 2

df["Scenario_Gap"] = (
    df["Complete_Profile_Compliance"] - df["Incomplete_Profile_Compliance"]
).abs()

baseline_complete = df.loc[df["Configuration"] == "Baseline model", "Complete_Profile_Compliance"].iloc[0]
baseline_incomplete = df.loc[df["Configuration"] == "Baseline model", "Incomplete_Profile_Compliance"].iloc[0]

df["Complete_Improvement_vs_Baseline"] = df["Complete_Profile_Compliance"] - baseline_complete
df["Incomplete_Improvement_vs_Baseline"] = df["Incomplete_Profile_Compliance"] - baseline_incomplete

prompt_complete = df.loc[df["Configuration"] == "Prompt-configured baseline", "Complete_Profile_Compliance"].iloc[0]
prompt_incomplete = df.loc[df["Configuration"] == "Prompt-configured baseline", "Incomplete_Profile_Compliance"].iloc[0]

df["Complete_Improvement_vs_Prompt"] = df["Complete_Profile_Compliance"] - prompt_complete
df["Incomplete_Improvement_vs_Prompt"] = df["Incomplete_Profile_Compliance"] - prompt_incomplete

ft_only = df[df["Configuration"].isin(["Fine-tuned v1", "Fine-tuned v2", "Fine-tuned v3", "Fine-tuned v4"])].copy()
ft_only["Version"] = [1, 2, 3, 4]

ft_only["Complete_Delta_vs_Previous"] = ft_only["Complete_Profile_Compliance"].diff()
ft_only["Incomplete_Delta_vs_Previous"] = ft_only["Incomplete_Profile_Compliance"].diff()

interpretive_table = df[[
    "Configuration",
    "Complete_Profile_Compliance",
    "Incomplete_Profile_Compliance",
    "Average_Compliance",
    "Scenario_Gap",
    "Complete_Improvement_vs_Baseline",
    "Incomplete_Improvement_vs_Baseline"
]].copy()

interpretive_table = interpretive_table.rename(columns={
    "Complete_Profile_Compliance": "Complete-profile compliance (%)",
    "Incomplete_Profile_Compliance": "Incomplete-profile compliance (%)",
    "Average_Compliance": "Average compliance (%)",
    "Scenario_Gap": "Absolute scenario gap (pp)",
    "Complete_Improvement_vs_Baseline": "Improvement vs baseline (complete, pp)",
    "Incomplete_Improvement_vs_Baseline": "Improvement vs baseline (incomplete, pp)",
})

# =========================================================
# SAVE TABLES
# =========================================================

df.to_csv(OUTPUT_DIR / "table14_data.csv", index=False)
df_long.to_csv(OUTPUT_DIR / "table14_long_format.csv", index=False)
summary_stats.to_csv(OUTPUT_DIR / "summary_statistics.csv", index=False)
ft_only.to_csv(OUTPUT_DIR / "fine_tuned_version_progression.csv", index=False)
interpretive_table.to_csv(OUTPUT_DIR / "interpretive_table.csv", index=False)

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n=== TABLE 14 DATA ===")
print(df.to_string(index=False))

print("\n=== SUMMARY STATISTICS ===")
print(summary_stats.round(2).to_string(index=False))

print("\n=== FINE-TUNED VERSION PROGRESSION ===")
print(ft_only[[
    "Configuration",
    "Complete_Profile_Compliance",
    "Incomplete_Profile_Compliance",
    "Complete_Delta_vs_Previous",
    "Incomplete_Delta_vs_Previous"
]].round(2).to_string(index=False))

# =========================================================
# GRAPH 1: GROUPED BAR CHART
# =========================================================

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(df))
width = 0.38

ax.bar(x - width/2, df["Complete_Profile_Compliance"], width, label="Complete-profile", color=colors[0])
ax.bar(x + width/2, df["Incomplete_Profile_Compliance"], width, label="Incomplete-profile", color=colors[1])

ax.set_title("Compliance by Model Configuration and Scenario Type")
ax.set_ylabel("Compliance (%)")
ax.set_xlabel("Configuration")
ax.set_xticks(x)
ax.set_xticklabels(df["Configuration"], rotation=30, ha="right")
ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "graph_1_grouped_bar_compliance.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# GRAPH 2: LINE CHART FOR FINE-TUNED VERSION PROGRESSION
# =========================================================

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(ft_only["Version"], ft_only["Complete_Profile_Compliance"], marker="o", label="Complete-profile", color=colors[0], linewidth=2)
ax.plot(ft_only["Version"], ft_only["Incomplete_Profile_Compliance"], marker="o", label="Incomplete-profile", color=colors[1], linewidth=2)

ax.set_title("Progression Across Fine-Tuning Iterations")
ax.set_xlabel("Fine-tuning version")
ax.set_ylabel("Compliance (%)")
ax.set_xticks(ft_only["Version"])
ax.set_ylim(0, 50)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "graph_2_finetuning_progression.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# GRAPH 3: AVERAGE COMPLIANCE RANKING
# =========================================================

df_ranked = df.sort_values("Average_Compliance", ascending=False)

fig, ax = plt.subplots(figsize=(11, 6))
ax.barh(df_ranked["Configuration"], df_ranked["Average_Compliance"], color=colors[2])
ax.set_title("Average Compliance Across Both Scenario Types")
ax.set_xlabel("Average compliance (%)")
ax.set_ylabel("Configuration")
ax.set_xlim(0, 110)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "graph_3_average_compliance_ranking.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# GRAPH 4: SCENARIO GAP
# =========================================================

fig, ax = plt.subplots(figsize=(11, 6))
ax.bar(df["Configuration"], df["Scenario_Gap"], color=colors[1])
ax.set_title("Absolute Gap Between Complete and Incomplete Scenario Compliance")
ax.set_ylabel("Absolute gap (percentage points)")
ax.set_xlabel("Configuration")
ax.set_xticks(range(len(df)))
ax.set_xticklabels(df["Configuration"], rotation=30, ha="right")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "graph_4_scenario_gap.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# GRAPH 5: IMPROVEMENT VS BASELINE
# =========================================================

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(df))
width = 0.38

ax.bar(x - width/2, df["Complete_Improvement_vs_Baseline"], width, label="Complete-profile improvement", color=colors[0])
ax.bar(x + width/2, df["Incomplete_Improvement_vs_Baseline"], width, label="Incomplete-profile improvement", color=colors[2])

ax.set_title("Improvement Relative to the Baseline Model")
ax.set_ylabel("Improvement (percentage points)")
ax.set_xlabel("Configuration")
ax.set_xticks(x)
ax.set_xticklabels(df["Configuration"], rotation=30, ha="right")
ax.axhline(0, linewidth=1, color="black")
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "graph_5_improvement_vs_baseline.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# GRAPH 6: TWO-DIMENSIONAL POSITIONING
# =========================================================

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(
    df["Complete_Profile_Compliance"],
    df["Incomplete_Profile_Compliance"],
    s=140,
    color=colors[0]
)

for _, row in df.iterrows():
    ax.annotate(
        row["Configuration"],
        (row["Complete_Profile_Compliance"], row["Incomplete_Profile_Compliance"]),
        xytext=(5, 5),
        textcoords="offset points"
    )

ax.set_title("Configuration Positioning Across the Two Compliance Dimensions")
ax.set_xlabel("Complete-profile compliance (%)")
ax.set_ylabel("Incomplete-profile compliance (%)")
ax.set_xlim(0, 105)
ax.set_ylim(0, 105)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "graph_6_two_dimensional_positioning.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# HIGH-LEVEL SUMMARY
# =========================================================

complete_mean = df["Complete_Profile_Compliance"].mean()
incomplete_mean = df["Incomplete_Profile_Compliance"].mean()

complete_std = df["Complete_Profile_Compliance"].std(ddof=1)
incomplete_std = df["Incomplete_Profile_Compliance"].std(ddof=1)

best_complete = df.loc[df["Complete_Profile_Compliance"].idxmax(), "Configuration"]
best_incomplete = df.loc[df["Incomplete_Profile_Compliance"].idxmax(), "Configuration"]

print("\n=== HIGH-LEVEL INTERPRETATION ===")
print(f"Mean complete-profile compliance: {complete_mean:.2f}%")
print(f"Mean incomplete-profile compliance: {incomplete_mean:.2f}%")
print(f"Standard deviation (complete-profile): {complete_std:.2f}")
print(f"Standard deviation (incomplete-profile): {incomplete_std:.2f}")
print(f"Best complete-profile performer: {best_complete}")
print(f"Best incomplete-profile performer: {best_incomplete}")

print(f"\nOutputs saved to: {OUTPUT_DIR.resolve()}")