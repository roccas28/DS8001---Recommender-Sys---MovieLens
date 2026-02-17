import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 12, 
    'font.family': 'sans-serif',
    'axes.titlesize': 14,
    'axes.labelsize': 12
})

def create_plots(csv_path='detailed_fold_results.csv'):
    if not os.path.exists(csv_path):    # Load Data
        print(f"Error: {csv_path} not found. Please update main.py to save detailed results.")
        return

    df = pd.read_csv(csv_path)

    # Box Plot - Stability Analysis
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="Algorithm", y="RMSE", hue="Algorithm", legend=False, palette="Set2", width=0.5, showfliers=False)
    sns.swarmplot(data=df, x="Algorithm", y="RMSE", color=".25", size=5)    # Swarmplot overlays data points to see folds
    
    plt.title("Algorithm Stability (RMSE Variance across 5 Folds)")
    plt.ylabel("RMSE")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig("plot_boxplot_rmse.png", dpi=300)
    print("Saved plot_boxplot_rmse.png")

    # Line Plot - Consistency Check
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="Fold", y="MAP", hue="Algorithm", style="Algorithm", 
                 markers=True, dashes=False, linewidth=2, palette="tab10")
    
    plt.title("Ranking Quality (MAP) consistency across Folds")
    plt.ylabel("Mean Average Precision (MAP)")
    plt.xlabel("Cross-Validation Fold")
    plt.xticks(range(1, 6)) # Force integer ticks for folds 1-5
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("plot_lineplot_map.png", dpi=300)
    print("Saved plot_lineplot_map.png")

    # Scatter Plot - Trade-off Analysis
    summary_df = df.groupby("Algorithm")[["RMSE", "Time"]].mean().reset_index()     # Mean for centroid
    
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=summary_df, x="Time", y="RMSE", hue="Algorithm", s=300, style="Algorithm", palette="deep")
    
    for i in range(summary_df.shape[0]):    # Annotation
        plt.text(
            summary_df.Time[i]+1, # Shift text slightly right
            summary_df.RMSE[i], 
            summary_df.Algorithm[i], 
            fontsize=10, 
            verticalalignment='center'
        )

    plt.title("Efficiency Frontier: Training Time vs. Accuracy")
    plt.xlabel("Training Time (Seconds)")
    plt.ylabel("Average RMSE")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    
    plt.tight_layout()
    plt.savefig("plot_scatter_tradeoff.png", dpi=300)
    print("Saved plot_scatter_tradeoff.png")

if __name__ == "__main__":
    create_plots()
