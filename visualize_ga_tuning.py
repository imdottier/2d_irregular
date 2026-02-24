import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def create_tuning_visualization(csv_file, dataset_name, output_file):
    """
    Create 4 scatter plots showing parameter impact on performance.
    
    Args:
        csv_file: Path to tuning results CSV
        dataset_name: Name of dataset for title
        output_file: Path to save PNG
    """
    df = pd.read_csv(csv_file)
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Parameter Tuning Analysis - {dataset_name}', fontsize=16, fontweight='bold')
    
    # Get top 3 for highlighting
    top3 = df.nsmallest(3, 'avg_width')
    
    # Color map based on performance (green=good, red=bad)
    norm = plt.Normalize(vmin=df['avg_width'].min(), vmax=df['avg_width'].max())
    cmap = plt.cm.RdYlGn_r  # Reversed so green is low (good)
    
    # 1. Population Strategy (pop_size vs generations) - ALL configs shown
    # Small jitter added for visibility when points overlap
    ax1 = axes[0, 0]
    jitter_x = np.random.normal(0, 1.5, size=len(df))  # Small random offset
    jitter_y = np.random.normal(0, 0.5, size=len(df))
    scatter1 = ax1.scatter(df['pop_size'] + jitter_x, df['generations'] + jitter_y, 
                          c=df['avg_width'], s=100, alpha=0.6, 
                          cmap=cmap, norm=norm, edgecolors='black', linewidth=0.5)
    ax1.set_xlabel('Population Size', fontsize=11)
    ax1.set_ylabel('Generations', fontsize=11)
    ax1.set_title(f'Population Strategy (n={len(df)})', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Crossover Rate vs Performance - ALL configs
    ax2 = axes[0, 1]
    scatter2 = ax2.scatter(df['crossover_rate'], df['avg_width'], 
                          s=100, alpha=0.6, 
                          c=df['avg_width'], cmap=cmap, norm=norm,
                          edgecolors='black', linewidth=0.5)
    ax2.set_xlabel('Crossover Rate', fontsize=11)
    ax2.set_ylabel('Average Width (lower is better)', fontsize=11)
    ax2.set_title('Crossover Rate Impact', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. Mutation Rate vs Performance - ALL configs
    ax3 = axes[1, 0]
    scatter3 = ax3.scatter(df['mutation_rate'], df['avg_width'], 
                          s=100, alpha=0.6,  # Fixed size for all points
                          c=df['avg_width'], cmap=cmap, norm=norm,
                          edgecolors='black', linewidth=0.5)
    ax3.set_xlabel('Mutation Rate', fontsize=11)
    ax3.set_ylabel('Average Width (lower is better)', fontsize=11)
    ax3.set_title('Mutation Rate Impact', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Elitism vs Performance - ALL configs (jitter for visibility since discrete)
    ax4 = axes[1, 1]
    jitter = np.random.normal(0, 0.08, size=len(df))  # Small offset to see overlaps
    scatter4 = ax4.scatter(df['elitism'] + jitter, df['avg_width'], 
                          s=100, alpha=0.6, 
                          c=df['avg_width'], cmap=cmap, norm=norm,
                          edgecolors='black', linewidth=0.5)
    ax4.set_xlabel('Elitism Count', fontsize=11)
    ax4.set_ylabel('Average Width (lower is better)', fontsize=11)
    ax4.set_title('Elitism Impact', fontsize=12, fontweight='bold')
    ax4.set_xticks(sorted(df['elitism'].unique()))
    ax4.grid(True, alpha=0.3)
    
    # No colorbar - color is self-explanatory (green=good, red=bad)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved visualization to: {output_file}")
    
    # Print summary statistics
    print(f"\n=== {dataset_name} - Top 3 Configurations ===")
    for i, (idx, row) in enumerate(top3.iterrows(), 1):
        print(f"\nRank {i}: {row['avg_width']:.2f} ± {row['std_dev']:.2f}")
        print(f"  pop={int(row['pop_size'])}, gen={int(row['generations'])}, "
              f"mut={row['mutation_rate']:.2f}, cross={row['crossover_rate']:.2f}, elit={int(row['elitism'])}")

# Generate visualizations for all 3 datasets
if __name__ == "__main__":
    datasets = [
        # ('tuning_random_albano.csv', 'Albano (24 items)', 'tuning_viz_albano.png'),
        ('tuning_random_swim.csv', 'Swim (48 items)', 'tuning_viz_swim.png'),
        # Add your third dataset here
        ('tuning_random_shirts.csv', 'Shirts (99 items)', 'tuning_viz_shirts.png'),
    ]
    
    for csv_file, dataset_name, output_file in datasets:
        try:
            create_tuning_visualization(csv_file, dataset_name, output_file)
        except FileNotFoundError:
            print(f"✗ File not found: {csv_file}")
        except Exception as e:
            print(f"✗ Error processing {csv_file}: {e}")
    
    print("\n✓ All visualizations complete!")