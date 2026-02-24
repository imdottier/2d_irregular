# 2D Irregular Nesting Optimization

An implementation of Genetic Algorithm and Ant Colony Optimization for solving the 2D irregular bin packing problem with No-Fit Polygons (NFP).

## Prerequisites

### C++ Dependencies
```bash
# On Ubuntu/Debian
sudo apt-get install nlohmann-json3-dev
```

### Python Dependencies
```bash
pip install pandas matplotlib seaborn numpy jupyter
```

## Quick Start

### Data source
You can get the data for this problem at https://github.com/ESICUP/datasets/tree/main/2d_irregular


### 1. Data Preprocessing
Run the Jupyter notebook (once) to parse XML files and compute NFPs:

```bash
jupyter notebook preprocess.ipynb
```

### 2. Batch Solving
Compile and run the batch solver to process all datasets:

```bash
# Compile with optimizations
g++ -std=c++17 -O3 -o batch_solver batch_solver.cpp -I/usr/include/eigen3

# Run batch solver (uses ACO by default)
./batch_solver
```

### 3. Visualize Solutions
View the packing results:

```bash
# Visualize all solutions from solutions/ directory
python visualize_cpp_solution.py
```

Result should look like this
![ACO_shirts](aco_shirts.png)

### 4. Compare with Optimal Solutions
Generate comparison plots against known optimal results:

```bash
python visualize_optimal_solutions.py
```

## Parameter Tuning

### Tune Genetic Algorithm
```bash
# Compile tuning script
g++ -std=c++17 -O3 -o tune_ga_random tune_ga_random.cpp -I/usr/include/eigen3

# Run random search (30 configs × 2 trials each)
./tune_ga_random albano 1  # Dataset name and seed
./tune_ga_random swim 1
./tune_ga_random shirts 1

# Output: tuning_random_<dataset>.csv with all configs and results
```

### Tune Ant Colony Optimization
```bash
# Compile ACO tuning
g++ -std=c++17 -O3 -o tune_aco_random tune_aco_random.cpp -I/usr/include/eigen3

# Run random search
./tune_aco_random albano 1
./tune_aco_random swim 1
./tune_aco_random shirts 1

# Output: tuning_aco_random_<dataset>.csv
```

### Visualize Tuning Results

**GA Parameter Analysis:**
```bash
python visualize_ga_tuning.py

# Generates tuning_viz_<dataset>.png with 4 plots:
# 1. Population Strategy (pop_size × generations)
# 2. Crossover Rate Impact
# 3. Mutation Rate Impact
# 4. Elitism Impact
```

**ACO Parameter Analysis:**
```bash
python visualize_aco_tuning.py

# Generates tuning_aco_viz_<dataset>.png with 6 plots:
# 1. Ant Strategy (num_ants × max_iterations)
# 2. Alpha (pheromone weight) Impact
# 3. Beta (heuristic weight) Impact
# 4. Evaporation Rate Impact
# 5. Q0 (exploitation ratio) Impact
# 6. Alpha × Beta Interaction (2D heatmap)
```
 
