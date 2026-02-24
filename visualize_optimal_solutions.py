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

def visualize_optimal_solution(json_file, output_image=None):
    """Visualize the optimal solution from a JSON file"""
    # Load problem data
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Check if best_solution exists
    if 'best_solution' not in data or data['best_solution'] is None:
        print(f"⚠ No best_solution found in {json_file}")
        return None, None
    
    if 'placements' not in data['best_solution']:
        print(f"⚠ No placements found in best_solution")
        return None, None
    
    board_height = data['board']['height']
    best_solution = data['best_solution']
    solution_width = best_solution['solution_width']
    
    # Build polygon type map
    poly_type_map = {}
    item_to_type_id = []
    
    for piece in data['pieces']:
        shape_id = piece['id']
        poly_type_map[shape_id] = piece
        for _ in range(piece['quantity']):
            item_to_type_id.append(shape_id)
    
    # Convert placements from shape_id to item_id format
    # Placements in JSON: {'id': shape_id, 'x': x, 'y': y, 'rotation': rot}
    placements = []
    shape_counters = {}
    for piece in data['pieces']:
        shape_counters[piece['id']] = 0
    
    for placement in best_solution['placements']:
        shape_id = placement['id']
        x = placement['x']
        y = placement['y']
        rotation = placement['rotation']
        
        # Calculate item_id
        item_id = 0
        for piece in sorted(data['pieces'], key=lambda p: p['id']):
            if piece['id'] < shape_id:
                item_id += piece['quantity']
            elif piece['id'] == shape_id:
                item_id += shape_counters[shape_id]
                shape_counters[shape_id] += 1
                break
        
        placements.append((x, y, item_id, rotation))
    
    # Visualize
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Draw sheet boundary
    sheet_rect = patches.Rectangle((0, 0), solution_width, board_height, 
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
    ax.set_xlim(-5, solution_width + 10)
    ax.set_ylim(-5, board_height + 5)
    ax.set_aspect('equal')
    ax.set_title(f"{dataset_name} (OPTIMAL) - Width: {solution_width:.2f}")
    plt.grid(True, linestyle=':', alpha=0.6)
    
    if output_image:
        plt.savefig(output_image, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_image}")
    else:
        plt.show()
    
    plt.close()
    
    return solution_width, len(placements)

def visualize_all_optimal_solutions(cleaned_dir="cleaned", plots_dir="optimal_plots"):
    """Visualize all optimal solutions from JSON files"""
    
    # Create plots directory
    os.makedirs(plots_dir, exist_ok=True)
    
    # Find all JSON files
    json_files = list(Path(cleaned_dir).glob("*_parsed.json"))
    
    if not json_files:
        print(f"No JSON files found in {cleaned_dir}/")
        return
    
    print(f"Found {len(json_files)} dataset(s) to visualize")
    print("=" * 80)
    
    results = []
    
    for json_file in sorted(json_files):
        dataset_name = json_file.stem.replace('_parsed', '')
        output_image = Path(plots_dir) / f"{dataset_name}.png"
        
        try:
            print(f"Processing: {dataset_name}")
            width, num_items = visualize_optimal_solution(str(json_file), str(output_image))
            if width is not None:
                results.append((dataset_name, width, num_items, "OK"))
                print(f"  Width: {width:.2f}, Items: {num_items}")
            else:
                results.append((dataset_name, 0, 0, "SKIP"))
        except Exception as e:
            print(f"✗ Error processing {dataset_name}: {e}")
            results.append((dataset_name, 0, 0, "ERROR"))
    
    print("\n" + "=" * 80)
    print(f"Visualization complete! Plots saved to {plots_dir}/")
    print(f"Successfully processed: {sum(1 for r in results if r[3] == 'OK')}/{len(results)}")

if __name__ == "__main__":
    visualize_all_optimal_solutions()

