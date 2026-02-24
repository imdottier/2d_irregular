import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def create_aco_tuning_visualization(csv_file, dataset_name, output_file):
    """
    Create 6 scatter plots showing ACO parameter impact on performance.
    
    Args:
        csv_file: Path to ACO tuning results CSV
        dataset_name: Name of dataset for title
        output_file: Path to save PNG
    """
    df = pd.read_csv(csv_file)
    
    # Create figure with 2x3 subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'ACO Parameter Tuning Analysis - {dataset_name}', fontsize=16, fontweight='bold')
    
    # Get top 3 for highlighting
    top3 = df.nsmallest(3, 'avg_width')
    
    # Color map based on performance (green=good, red=bad)
    norm = plt.Normalize(vmin=df['avg_width'].min(), vmax=df['avg_width'].max())
    cmap = plt.cm.RdYlGn_r  # Reversed so green is low (good)
    
    # 1. Ant Strategy (num_ants vs max_iterations) - ALL configs shown
    ax1 = axes[0, 0]
    jitter_x = np.random.normal(0, 2.0, size=len(df))  # Small random offset for visibility
    jitter_y = np.random.normal(0, 3.0, size=len(df))
    scatter1 = ax1.scatter(df['num_ants'] + jitter_x, df['max_iterations'] + jitter_y, 
                          c=df['avg_width'], s=150, alpha=0.7, 
                          cmap=cmap, norm=norm, edgecolors='black', linewidth=0.5)
    ax1.set_xlabel('Number of Ants', fontsize=11)
    ax1.set_ylabel('Max Iterations', fontsize=11)
    ax1.set_title(f'Ant Strategy (n={len(df)})', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Alpha (Pheromone Weight) vs Performance
    ax2 = axes[0, 1]
    jitter_alpha = np.random.normal(0, 0.03, size=len(df))  # Small jitter for discrete values
    scatter2 = ax2.scatter(df['alpha'] + jitter_alpha, df['avg_width'], 
                          s=100, alpha=0.6, 
                          c=df['avg_width'], cmap=cmap, norm=norm,
                          edgecolors='black', linewidth=0.5)
    ax2.set_xlabel('Alpha (α) - Pheromone Weight', fontsize=11)
    ax2.set_ylabel('Average Width (lower is better)', fontsize=11)
    ax2.set_title('Alpha Impact', fontsize=12, fontweight='bold')
    ax2.set_xticks([1.0, 1.5, 2.0])
    ax2.grid(True, alpha=0.3)
    
    # 3. Beta (Heuristic Weight) vs Performance
    ax3 = axes[0, 2]
    jitter_beta = np.random.normal(0, 0.05, size=len(df))  # Small jitter for discrete values
    scatter3 = ax3.scatter(df['beta'] + jitter_beta, df['avg_width'], 
                          s=100, alpha=0.6, 
                          c=df['avg_width'], cmap=cmap, norm=norm,
                          edgecolors='black', linewidth=0.5)
    ax3.set_xlabel('Beta (β) - Heuristic Weight', fontsize=11)
    ax3.set_ylabel('Average Width (lower is better)', fontsize=11)
    ax3.set_title('Beta Impact', fontsize=12, fontweight='bold')
    ax3.set_xticks([1.0, 2.0, 3.0, 4.0])
    ax3.grid(True, alpha=0.3)
    
    # 4. Evaporation Rate vs Performance
    ax4 = axes[1, 0]
    jitter_evap = np.random.normal(0, 0.01, size=len(df))  # Small jitter for discrete values
    scatter4 = ax4.scatter(df['evaporation'] + jitter_evap, df['avg_width'], 
                          s=100, alpha=0.6, 
                          c=df['avg_width'], cmap=cmap, norm=norm,
                          edgecolors='black', linewidth=0.5)
    ax4.set_xlabel('Evaporation Rate (ρ)', fontsize=11)
    ax4.set_ylabel('Average Width (lower is better)', fontsize=11)
    ax4.set_title('Evaporation Impact', fontsize=12, fontweight='bold')
    ax4.set_xticks([0.1, 0.2, 0.3])
    ax4.grid(True, alpha=0.3)
    
    # 5. Q0 (Exploitation) vs Performance
    ax5 = axes[1, 1]
    jitter_q0 = np.random.normal(0, 0.005, size=len(df))  # Small jitter for discrete values
    scatter5 = ax5.scatter(df['q0'] + jitter_q0, df['avg_width'], 
                          s=100, alpha=0.6, 
                          c=df['avg_width'], cmap=cmap, norm=norm,
                          edgecolors='black', linewidth=0.5)
    ax5.set_xlabel('Q0 - Exploitation Ratio', fontsize=11)
    ax5.set_ylabel('Average Width (lower is better)', fontsize=11)
    ax5.set_title('Exploitation vs Exploration', fontsize=12, fontweight='bold')
    ax5.set_xticks([0.85, 0.90, 0.95])
    ax5.grid(True, alpha=0.3)
    
    # 6. Alpha vs Beta Interaction (2D heatmap-style)
    ax6 = axes[1, 2]
    # Create scatter with size indicating performance
    scatter6 = ax6.scatter(df['alpha'], df['beta'], 
                          s=200, alpha=0.6,
                          c=df['avg_width'], cmap=cmap, norm=norm,
                          edgecolors='black', linewidth=0.5)
    ax6.set_xlabel('Alpha (α) - Pheromone Weight', fontsize=11)
    ax6.set_ylabel('Beta (β) - Heuristic Weight', fontsize=11)
    ax6.set_title('Alpha × Beta Interaction', fontsize=12, fontweight='bold')
    ax6.set_xticks([1.0, 1.5, 2.0])
    ax6.set_yticks([1.0, 2.0, 3.0, 4.0])
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved visualization to: {output_file}")
    
    # Print summary statistics
    print(f"\n=== {dataset_name} - Top 3 Configurations ===")
    for i, (idx, row) in enumerate(top3.iterrows(), 1):
        print(f"\nRank {i}: {row['avg_width']:.2f} ± {row['std_dev']:.2f}")
        print(f"  ants={int(row['num_ants'])}, iters={int(row['max_iterations'])} (evals={int(row['total_evals'])})")
        print(f"  α={row['alpha']:.2f}, β={row['beta']:.2f}, ρ={row['evaporation']:.2f}, q0={row['q0']:.2f}")

# Generate visualizations for all datasets
if __name__ == "__main__":
    datasets = [
        ('tuning_aco_random_albano.csv', 'Albano (24 items)', 'tuning_aco_viz_albano.png'),
        ('tuning_aco_random_swim.csv', 'Swim (48 items)', 'tuning_aco_viz_swim.png'),
        ('tuning_aco_random_shirts.csv', 'Shirts (99 items)', 'tuning_aco_viz_shirts.png'),
    ]
    
    for csv_file, dataset_name, output_file in datasets:
        try:
            create_aco_tuning_visualization(csv_file, dataset_name, output_file)
        except FileNotFoundError:
            print(f"✗ File not found: {csv_file}")
        except Exception as e:
            print(f"✗ Error processing {csv_file}: {e}")
    
    print("\n✓ All ACO visualizations complete!")
