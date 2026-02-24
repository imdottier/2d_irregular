import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
import os
from pathlib import Path

def rotate_polygon(vertices, angle_idx):
    """Rotate polygon by angle_idx (0=0°, 1=90°, 2=180°, 3=270°)"""
    angle = angle_idx * 90
    radians = math.radians(angle)
    cos_angle = math.cos(radians)
    sin_angle = math.sin(radians)
    
    rotated = []
    for x, y in vertices:
        new_x = x * cos_angle - y * sin_angle
        new_y = x * sin_angle + y * cos_angle
        rotated.append((new_x, new_y))
    return rotated

def visualize_solution(json_file, solution_file, output_image=None):
    """Visualize a single solution"""
    # Load problem data
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    board_height = data['board']['height']
    
    # Build polygon type map
    poly_type_map = {}
    item_to_type_id = []
    
    for piece in data['pieces']:
        shape_id = piece['id']
        poly_type_map[shape_id] = piece
        for _ in range(piece['quantity']):
            item_to_type_id.append(shape_id)
    
    # Load solution
    placements = []
    with open(solution_file, 'r') as f:
        n = int(f.readline().strip())
        for _ in range(n):
            parts = f.readline().strip().split()
            x, y = float(parts[0]), float(parts[1])
            item_id, rotation = int(parts[2]), int(parts[3])
            placements.append((x, y, item_id, rotation))
    
    # Calculate width
    max_x = 0
    for x, y, item_id, rot in placements:
        shape_id = item_to_type_id[item_id]
        vertices = poly_type_map[shape_id]['vertices']
        rotated = rotate_polygon(vertices, rot)
        for vx, vy in rotated:
            max_x = max(max_x, x + vx)
    
    # Visualize
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Draw sheet boundary
    sheet_rect = patches.Rectangle((0, 0), max_x, board_height, 
                                   linewidth=2, edgecolor='black', 
                                   facecolor='none', linestyle='--')
    ax.add_patch(sheet_rect)
    
    # Draw items
    cmap = plt.get_cmap('tab20')
    
    for i, (place_x, place_y, item_id, rot_idx) in enumerate(placements):
        shape_id = item_to_type_id[item_id]
        vertices = poly_type_map[shape_id]['vertices']
        
        rotated_verts = rotate_polygon(vertices, rot_idx)
        
        final_verts = []
        x_coords, y_coords = [], []
        
        for vx, vy in rotated_verts:
            fx = vx + place_x
            fy = vy + place_y
            final_verts.append((fx, fy))
            x_coords.append(fx)
            y_coords.append(fy)
        
        color = cmap(i % 20)
        poly_patch = patches.Polygon(
            final_verts, 
            closed=True, 
            edgecolor='black',
            facecolor=color, 
            alpha=0.5,
            hatch='//',
            linewidth=1.5
        )
        ax.add_patch(poly_patch)
        
        # Add label
        center_x = sum(x_coords) / len(x_coords)
        center_y = sum(y_coords) / len(y_coords)
        ax.text(center_x, center_y, str(item_id), 
                fontsize=9, ha='center', va='center', fontweight='bold',
                color='white', bbox=dict(boxstyle="circle,pad=0.1", fc="black", alpha=0.3))
    
    dataset_name = Path(json_file).stem.replace('_parsed', '')
    ax.set_xlim(-5, max_x + 10)
    ax.set_ylim(-5, board_height + 5)
    ax.set_aspect('equal')
    ax.set_title(f"{dataset_name} - Width: {max_x:.2f}")
    plt.grid(True, linestyle=':', alpha=0.6)
    
    if output_image:
        plt.savefig(output_image, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_image}")
    else:
        plt.show()
    
    plt.close()
    
    return max_x, len(placements)

def visualize_all_solutions(cleaned_dir="cleaned", solutions_dir="solutions", plots_dir="plots"):
    """Visualize all solutions in the solutions directory"""
    
    # Create plots directory
    os.makedirs(plots_dir, exist_ok=True)
    
    # Find all solution files
    solution_files = list(Path(solutions_dir).glob("*.txt"))
    
    if not solution_files:
        print(f"No solution files found in {solutions_dir}/")
        return
    
    print(f"Found {len(solution_files)} solution(s) to visualize")
    print("=" * 80)
    
    results = []
    
    for sol_file in sorted(solution_files):
        dataset_name = sol_file.stem
        
        # Find corresponding JSON file
        json_candidates = [
            Path(cleaned_dir) / f"{dataset_name}_parsed.json",
            Path(cleaned_dir) / f"{dataset_name}.json"
        ]
        
        json_file = None
        for candidate in json_candidates:
            if candidate.exists():
                json_file = candidate
                break
        
        if not json_file:
            print(f"⚠ Skipping {dataset_name}: No matching JSON file found")
            continue
        
        output_image = Path(plots_dir) / f"{dataset_name}.png"
        
        try:
            print(f"Processing: {dataset_name}")
            width, num_items = visualize_solution(str(json_file), str(sol_file), str(output_image))
            results.append((dataset_name, width, num_items, "OK"))
            print(f"  Width: {width:.2f}, Items: {num_items}")
        except Exception as e:
            print(f"✗ Error processing {dataset_name}: {e}")
            results.append((dataset_name, 0, 0, "ERROR"))
    
    print("\n" + "=" * 80)
    print(f"Visualization complete! Plots saved to {plots_dir}/")
    print(f"Successfully processed: {sum(1 for r in results if r[3] == 'OK')}/{len(results)}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Single file mode
        json_file = sys.argv[1]
        solution_file = sys.argv[2] if len(sys.argv) > 2 else "solutions/blaz.txt"
        visualize_solution(json_file, solution_file)
    else:
        # Batch mode - visualize all solutions
        visualize_all_solutions(solutions_dir="test_aco", plots_dir="test_plots_aco")
