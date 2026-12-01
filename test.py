import numpy as np
import matplotlib.pyplot as plt
from algo import bat_algorithm

# Define the Sphere function
def sphere(x):
    return np.sum(x**2)

best_solutions = []
best_fitnesses = []
for i in range(20):
    # Run the Bat Algorithm
    best_solution, best_fitness = bat_algorithm(
        objective=sphere, dim=2, lb=-5.12, ub=5.12, n=20, t_max=500, seed=42+i
    )
    best_solutions.append(best_solution)
    best_fitnesses.append(best_fitness)

# --- 1. Format the 20 runs into table rows ---
columns = ["Run", "Best Solution (x1, x2)", "Best Fitness"]
rows = []

for i, (sol, fit) in enumerate(zip(best_solutions, best_fitnesses), start=1):
    # Format the 2D array nicely (e.g., "[0.0012, -0.0004]")
    sol_str = f"[{sol[0]:.4f}, {sol[1]:.4f}]"
    # Scientific notation (.4e) works great for Sphere function values near 0
    fit_str = f"{fit:.4e}"
    rows.append([f"Run {i}", sol_str, fit_str])

# --- 2. Highlight the overall best run ---
best_idx = int(np.argmin(best_fitnesses))  # Assuming minimization for Sphere

# --- 3. Create figure (height scales automatically with row count) ---
fig, ax = plt.subplots(figsize=(7.5, len(rows) * 0.35 + 0.8))
ax.axis("off")

table = ax.table(
    cellText=rows,
    colLabels=columns,
    loc="center",
    cellLoc="center",
    colWidths=[0.18, 0.46, 0.36],
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.5)

# --- 4. Style header, alternating rows, and highlight the winner ---
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#CCCCCC")
    if row == 0:  # Header row
        cell.set_facecolor("#2C3E50")
        cell.get_text().set_color("white")
        cell.get_text().set_weight("bold")
    elif row == best_idx + 1:  # Best overall run (light green highlight)
        cell.set_facecolor("#D4EFDF")
        cell.get_text().set_weight("bold")
    elif row % 2 == 1:  # Alternating row shading
        cell.set_facecolor("#F8F9FA")

plt.savefig("bat_algorithm_results.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.close()

stats_rows = [
    ["Minimum (Best)", f"{np.min(best_fitnesses):.4e}"],
    ["Maximum (Worst)", f"{np.max(best_fitnesses):.4e}"],
    ["Mean", f"{np.mean(best_fitnesses):.4e}"],
    ["Standard Deviation", f"{np.std(best_fitnesses):.4e}"],
]

fig, ax = plt.subplots(figsize=(5.5, 2.5))
ax.axis("off")

table = ax.table(
    cellText=stats_rows,
    colLabels=["Statistic (20 Runs)", "Fitness Value"],
    loc="center",
    cellLoc="center",
    colWidths=[0.55, 0.45],
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 1.7)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#CCCCCC")
    if row == 0:
        cell.set_facecolor("#2C3E50")
        cell.get_text().set_color("white")
        cell.get_text().set_weight("bold")
    elif row % 2 == 1:
        cell.set_facecolor("#F8F9FA")

plt.savefig("summary_stats.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
plt.close()
