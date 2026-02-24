#ifndef ACO_SOLVER_CPP
#define ACO_SOLVER_CPP

// NOTE: This file relies on types defined in ga_with_real_layer.cpp
// All necessary headers and using statements come from ga_with_real_layer.cpp
// which is #included before this file in batch_solver.cpp
// VSCode may show errors here but compilation works fine.

// Forward declarations to silence VSCode IntelliSense (actual definitions are in ga_with_real_layer.cpp)
#include <vector>
#include <map>
#include <unordered_map>
#include <tuple>
#include <string>
#include <random>
#include <iostream>
#include <fstream>
#include <sstream>
#include <limits>
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>

using namespace std;
using json = nlohmann::json;

// Duplicate struct definitions ONLY for IntelliSense - actual defs come from ga_with_real_layer.cpp
#ifndef GA_WITH_REAL_LAYER_CPP

struct Point {
    double x, y;
    Point(double x = 0, double y = 0) : x(x), y(y) {}
};

struct BBox {
    double x_min, y_min, x_max, y_max;
};

struct Gene {
    int item_id;
    int rotation;
};

struct Placement {
    double x, y;
    int item_id;
    int rotation;
};

struct PolygonType {
    int shape_id;
    vector<Point> vertices;
    vector<int> allowed_orientations;
};

struct NFPPolygon {
    vector<Point> vertices;
    vector<double> x1, y1, x2, y2;
    void prepare();
};

struct TupleHash {
    size_t operator()(const tuple<int,int,int,int>& t) const {
        auto h1 = hash<int>{}(get<0>(t));
        auto h2 = hash<int>{}(get<1>(t));
        auto h3 = hash<int>{}(get<2>(t));
        auto h4 = hash<int>{}(get<3>(t));
        return h1 ^ (h2 << 1) ^ (h3 << 2) ^ (h4 << 3);
    }
};

struct PairHash {
    size_t operator()(const pair<int,int>& p) const {
        auto h1 = hash<int>{}(p.first);
        auto h2 = hash<int>{}(p.second);
        return h1 ^ (h2 << 1);
    }
};

extern mt19937 rng;
vector<Point> rotate_polygon(const vector<Point>& vertices, int angle_idx);
bool is_point_inside_polygon(double x, double y, const NFPPolygon& poly);

#endif  // GA_WITH_REAL_LAYER_CPP

// Ant Colony Optimization Solver
class AntColonyOptSolver {
private:
    vector<PolygonType> polygon_types;
    map<int, int> quantities;
    double sheet_height;
    
    // ACO parameters
    int num_ants;
    int max_iterations;
    double alpha;          // pheromone importance (adaptive)
    double beta;           // heuristic importance (adaptive)
    double evaporation;    // pheromone evaporation rate
    double q0;             // exploitation vs exploration balance
    
    // Adaptive parameters
    double initial_alpha;
    double initial_beta;
    double initial_q0;
    int stagnation_counter;
    
    map<int, PolygonType> poly_type_map;
    vector<int> item_to_type_id;
    int n_items;

    // NFP library: map from (static_id, static_rot, orbit_id, orbit_rot) to NFPPolygon
    unordered_map<tuple<int,int,int,int>, NFPPolygon, TupleHash> nfp_library;

    // Bounding boxes: map from (shape_id, rotation) to BBox
    unordered_map<pair<int,int>, BBox, PairHash> bounding_boxes;

    // Pheromone matrices
    vector<vector<double>> pheromones;        // [item_i][item_j] = pheromone for placing j after i
    vector<vector<double>> rotation_pheromones; // [item_i][rotation] = pheromone for rotation choice
    
    // Heuristic information (cached)
    vector<double> item_area;
    vector<double> item_height;
    vector<double> item_width;
    vector<double> item_aspect_ratio;  // width/height for compactness
    vector<double> item_perimeter;

public:
    struct ACOParams {
        int num_ants;
        int max_iterations;
        double alpha;
        double beta;
        double evaporation;
        double q0;
    };
    
    static ACOParams get_params_for_items(int n_items) {
        ACOParams params;
        
        if (n_items < 33) {
            params.num_ants = 60;
            params.max_iterations = 75;

        } else if (n_items < 66) {
            params.num_ants = 25;
            params.max_iterations = 40;

        } else {
            params.num_ants = 20;
            params.max_iterations = 50;
        }
        
        // Standard ACO parameters
        params.alpha = 1.5;           // pheromone weight
        params.beta = 1.5;            // heuristic weight (REDUCED - let pheromones matter more)
        params.evaporation = 0.15;    // 15% evaporation (faster forgetting)
        params.q0 = 0.8;              // 80% exploitation, 20% exploration (more exploration)
        
        return params;
    }
    
    AntColonyOptSolver(
        const vector<PolygonType>& poly_types,
        const map<int, int>& quants,
        double height,
        int n_ants = 25,
        int max_iters = 80,
        double alph = 1.0,
        double bet = 2.0,
        double evap = 0.1,
        double q_zero = 0.9,
        int seed = 42
    ) : polygon_types(poly_types), quantities(quants), sheet_height(height),
        num_ants(n_ants), max_iterations(max_iters), alpha(alph), beta(bet),
        evaporation(evap), q0(q_zero), initial_alpha(alph), initial_beta(bet),
        initial_q0(q_zero), stagnation_counter(0) {
        
        // Seed the global RNG - ensures each run produces different results
        // In batch_solver, each run gets a unique seed from the seed generator
        rng.seed(seed);
        
        // Build poly_type_map
        for (const auto& pt : polygon_types) {
            poly_type_map[pt.shape_id] = pt;
        }
        
        // Build item_to_type_id
        for (const auto& [shape_id, qty] : quantities) {
            for (int i = 0; i < qty; i++) {
                item_to_type_id.push_back(shape_id);
            }
        }
        n_items = item_to_type_id.size();
        
        // Filter orientations based on height
        filter_orientations();
        
        // Initialize bounding boxes
        init_bounding_boxes();
        
        // Initialize pheromones
        init_pheromones();
        
        // Compute heuristic information
        compute_heuristics();
    }
    
    void load_nfp_library(const json& nfp_json, ostream& log = cout) {
        for (auto& [key_str, nfp_data] : nfp_json.items()) {
            // Parse key: "0_0.0_1_180.0"
            vector<string> parts;
            stringstream ss(key_str);
            string part;
            while (getline(ss, part, '_')) {
                parts.push_back(part);
            }
            
            if (parts.size() != 4) continue;
            
            int st_id = stoi(parts[0]);
            int st_orient = (int)(stod(parts[1]) / 90.0);
            int ob_id = stoi(parts[2]);
            int ob_orient = (int)(stod(parts[3]) / 90.0);
            
            NFPPolygon nfp;
            for (const auto& v : nfp_data["vertices"]) {
                nfp.vertices.push_back(Point(v[0], v[1]));
            }
            nfp.prepare();
            
            nfp_library[make_tuple(st_id, st_orient, ob_id, ob_orient)] = nfp;
        }
        
        log << "Loaded " << nfp_library.size() << " NFPs for ACO" << endl;
    }

    vector<Placement> solve(const string& output_file, ostream& log = cout) {
        vector<Gene> best_solution;
        double best_width = numeric_limits<double>::infinity();
        vector<Placement> best_placements;
        
        // Track iteration-best for pheromone updates
        int iterations_without_improvement = 0;
        const int max_no_improve = 20;
        
        for (int iter = 0; iter < max_iterations; ++iter) {
            vector<pair<vector<Gene>, double>> ant_solutions;
            ant_solutions.reserve(num_ants);
            
            // Each ant constructs a solution
            for (int ant = 0; ant < num_ants; ++ant) {
                vector<Gene> solution = construct_solution();
                // Use expensive decoder for high-quality evaluation
                auto placements = decode_solution_expensive(solution);
                double width = calculate_width(placements);
                ant_solutions.push_back({solution, width});
                
                // Update global best
                if (width < best_width - 1e-6) {
                    best_width = width;
                    best_solution = solution;
                    best_placements = placements;
                    iterations_without_improvement = 0;
                    log << "  [ACO] Iteration " << iter << " - New best width: " << best_width << endl;
                }
            }
            
            // Evaporate pheromones
            evaporate_pheromones();
            
            // Elite ant strategy: deposit from top 3 ants + global best
            sort(ant_solutions.begin(), ant_solutions.end(), 
                 [](const auto& a, const auto& b) { return a.second < b.second; });
            
            int elite_count = min(3, (int)ant_solutions.size());
            for (int i = 0; i < elite_count; ++i) {
                double weight = 1.0 / (i + 1.0); // top ant gets more weight
                deposit_pheromones(ant_solutions[i].first, ant_solutions[i].second, weight);
            }
            deposit_pheromones(best_solution, best_width, 3.0); // global best (strongest)
            
            iterations_without_improvement++;
            
            // ADAPTIVE PARAMETERS RE-ENABLED
            // Aggressive diversity injection when stuck
            if (iterations_without_improvement > 7) {
                stagnation_counter++;
                
                // Phase 1: Gradual parameter shift (iterations 11-20)
                if (iterations_without_improvement <= 14) {
                    alpha = max(0.3, initial_alpha - 0.1 * (stagnation_counter / 3.0));
                    beta = min(4.0, initial_beta + 0.3 * (stagnation_counter / 3.0));
                    q0 = max(0.5, 0.9 - 0.05 * stagnation_counter);
                }
                // Phase 2: Pheromone reset if still stuck (iterations 21+)
                else if (stagnation_counter >= 20) {
                    log << "  [ACO] Pheromone reset - diversifying search" << endl;
                    // Partial pheromone reset (keep 30% of current trails)
                    for (auto& row : pheromones) {
                        for (auto& p : row) {
                            p = p * 0.3 + 0.7; // blend with initial value
                        }
                    }
                    for (auto& row : rotation_pheromones) {
                        for (auto& p : row) {
                            p = p * 0.3 + 0.7;
                        }
                    }
                    // Force more exploration
                    alpha = 0.3;
                    beta = 4.0;
                    q0 = 0.5;
                }
            } else {
                stagnation_counter = 0;
                // Reset to initial values when improving
                alpha = initial_alpha;
                beta = initial_beta;
                q0 = initial_q0;  // Use the saved initial q0 parameter
            }
            
            // if (iterations_without_improvement >= max_no_improve) {
            //     log << "  [ACO] Early stopping at iteration " << iter << " (no improvement)" << endl;
            //     break;
            // }
            
            // Print every iteration (not just every 5)
            log << "Iteration " << (iter + 1) << "/" << max_iterations 
                << " - Best: " << best_width 
                << " (α=" << alpha << ", β=" << beta << ", q0=" << q0 
                << ", stag=" << iterations_without_improvement << ")" << endl;
        
        }
        
        log << "ACO completed - Final best width: " << best_width << endl;
        
        // Apply lightweight local search to best solution
        log << "Applying local search to ACO result..." << endl;
        auto improved = lightweight_local_search(best_solution);
        // Use expensive decoder for final solution - max quality
        auto improved_placements = decode_solution_expensive(improved);
        double improved_width = calculate_width(improved_placements);
        
        if (improved_width < best_width - 1e-6) {
            log << "Local search improved width from " << best_width 
                << " to " << improved_width << endl;
            best_width = improved_width;
            best_placements = improved_placements;
        }
        
        write_solution(best_placements, output_file, log);
        return best_placements;
    }
    
    double get_width(const vector<Placement>& placements) {
        return calculate_width(placements);
    }

private:
    void filter_orientations() {
        for (auto& poly_type : polygon_types) {
            vector<int> valid_orientations;
            for (int angle_idx : poly_type.allowed_orientations) {
                auto rotated = rotate_polygon(poly_type.vertices, angle_idx);
                double min_y = numeric_limits<double>::infinity();
                double max_y = -numeric_limits<double>::infinity();
                for (const auto& v : rotated) {
                    min_y = min(min_y, v.y);
                    max_y = max(max_y, v.y);
                }
                if (max_y - min_y <= sheet_height) {
                    valid_orientations.push_back(angle_idx);
                }
            }
            poly_type.allowed_orientations = valid_orientations;
        }
    }
    
    void init_bounding_boxes() {
        for (const auto& poly_type : polygon_types) {
            for (int angle_idx : poly_type.allowed_orientations) {
                auto rotated = rotate_polygon(poly_type.vertices, angle_idx);
                BBox bbox;
                bbox.x_min = bbox.y_min = numeric_limits<double>::infinity();
                bbox.x_max = bbox.y_max = -numeric_limits<double>::infinity();
                
                for (const auto& v : rotated) {
                    bbox.x_min = min(bbox.x_min, v.x);
                    bbox.y_min = min(bbox.y_min, v.y);
                    bbox.x_max = max(bbox.x_max, v.x);
                    bbox.y_max = max(bbox.y_max, v.y);
                }
                
                bounding_boxes[{poly_type.shape_id, angle_idx}] = bbox;
            }
        }
    }
    
    void init_pheromones() {
        // Initialize ordering pheromones with LARGE random perturbations
        // This creates significant diversity between runs
        uniform_real_distribution<double> noise_dist(0.5, 1.5);  // ±50% variation
        double init_pheromone = 1.0;
        
        pheromones.assign(n_items, vector<double>(n_items, 0.0));
        for (int i = 0; i < n_items; ++i) {
            for (int j = 0; j < n_items; ++j) {
                pheromones[i][j] = init_pheromone * noise_dist(rng);
            }
        }
        
        // Initialize rotation pheromones with large random perturbations
        rotation_pheromones.assign(n_items, vector<double>(4, 0.0));
        for (int i = 0; i < n_items; ++i) {
            for (int r = 0; r < 4; ++r) {
                rotation_pheromones[i][r] = init_pheromone * noise_dist(rng);
            }
        }
    }
    
    void compute_heuristics() {
        item_area.assign(n_items, 0.0);
        item_height.assign(n_items, 0.0);
        item_width.assign(n_items, 0.0);
        item_aspect_ratio.assign(n_items, 1.0);
        item_perimeter.assign(n_items, 0.0);
        
        for (int item_idx = 0; item_idx < n_items; ++item_idx) {
            int shape_id = item_to_type_id[item_idx];
            const auto &poly_type = poly_type_map[shape_id];
            
            if (poly_type.vertices.size() >= 3) {
                // polygon area via shoelace formula
                const auto &v = poly_type.vertices;
                double A = 0.0;
                double P = 0.0;
                for (size_t k = 0, m = v.size(); k < m; ++k) {
                    size_t kk = (k + 1) % m;
                    A += v[k].x * v[kk].y - v[kk].x * v[k].y;
                    double dx = v[kk].x - v[k].x;
                    double dy = v[kk].y - v[k].y;
                    P += sqrt(dx * dx + dy * dy);
                }
                item_area[item_idx] = fabs(A) * 0.5;
                item_perimeter[item_idx] = P;
            }
            
            // approximate width/height from bbox at rotation 0 if available
            auto it_bb0 = bounding_boxes.find({shape_id, 0});
            if (it_bb0 != bounding_boxes.end()) {
                const BBox &bb = it_bb0->second;
                item_width[item_idx] = bb.x_max - bb.x_min;
                item_height[item_idx] = bb.y_max - bb.y_min;
                
                // Compute aspect ratio (prefer square-ish shapes for better packing)
                if (item_height[item_idx] > 0.01) {
                    double ratio = item_width[item_idx] / item_height[item_idx];
                    item_aspect_ratio[item_idx] = min(ratio, 1.0 / ratio); // normalize to [0,1]
                }
            }
        }
    }
    
    // Construct a solution using ACO probabilistic selection
    vector<Gene> construct_solution() {
        vector<Gene> solution;
        solution.reserve(n_items);
        vector<bool> placed(n_items, false);
        
        // Start with a diversified strategy
        uniform_real_distribution<double> real_dist(0.0, 1.0);
        int current_item;
        
        double r = real_dist(rng);
        if (r < 0.4) {
            // Start with largest item (heuristic)
            current_item = max_element(item_area.begin(), item_area.end()) - item_area.begin();
        } else if (r < 0.7) {
            // Start with best heuristic value (most packable)
            double best_heuristic = -1.0;
            current_item = 0;
            for (int i = 0; i < n_items; ++i) {
                double h = get_heuristic_value(i);
                if (h > best_heuristic) {
                    best_heuristic = h;
                    current_item = i;
                }
            }
        } else {
            // Random start for diversity
            uniform_int_distribution<int> dist(0, n_items - 1);
            current_item = dist(rng);
        }
        
        // Select rotation for first item
        int rotation = select_rotation(current_item);
        Gene g{current_item, rotation};
        solution.push_back(g);
        placed[current_item] = true;
        
        // Build the rest of the solution
        while (solution.size() < n_items) {
            int next_item = select_next_item(current_item, placed);
            int next_rotation = select_rotation(next_item);
            
            Gene g{next_item, next_rotation};
            solution.push_back(g);
            placed[next_item] = true;
            current_item = next_item;
        }
        
        return solution;
    }
    
    // Select next item based on pheromones and heuristic
    int select_next_item(int current_item, const vector<bool>& placed) {
        uniform_real_distribution<double> real_dist(0.0, 1.0);
        
        // Exploitation vs exploration
        if (real_dist(rng) < q0) {
            // Exploitation: choose best according to pheromone * heuristic
            double best_value = -1.0;
            int best_item = -1;
            
            for (int item = 0; item < n_items; ++item) {
                if (placed[item]) continue;
                
                double pheromone = pheromones[current_item][item];
                double heuristic = get_heuristic_value(item);
                double value = pow(pheromone, alpha) * pow(heuristic, beta);
                
                if (value > best_value) {
                    best_value = value;
                    best_item = item;
                }
            }
            
            return best_item;
        } else {
            // Exploration: probabilistic selection
            vector<double> probabilities;
            vector<int> candidates;
            double sum = 0.0;
            
            for (int item = 0; item < n_items; ++item) {
                if (placed[item]) continue;
                
                double pheromone = pheromones[current_item][item];
                double heuristic = get_heuristic_value(item);
                double value = pow(pheromone, alpha) * pow(heuristic, beta);
                
                probabilities.push_back(value);
                candidates.push_back(item);
                sum += value;
            }
            
            // Normalize probabilities
            for (auto& p : probabilities) {
                p /= sum;
            }
            
            // Roulette wheel selection
            double r = real_dist(rng);
            double cumulative = 0.0;
            for (size_t i = 0; i < probabilities.size(); ++i) {
                cumulative += probabilities[i];
                if (r <= cumulative) {
                    return candidates[i];
                }
            }
            
            return candidates.back();
        }
    }
    
    // Select rotation for an item (smarter: pheromone + height + width)
    int select_rotation(int item_id) {
        int shape_id = item_to_type_id[item_id];
        const auto &poly_type = poly_type_map[shape_id];
        
        if (poly_type.allowed_orientations.empty()) return 0;
        if (poly_type.allowed_orientations.size() == 1) return poly_type.allowed_orientations[0];
        
        uniform_real_distribution<double> real_dist(0.0, 1.0);
        
        if (real_dist(rng) < q0) {
            // Exploitation: combine pheromone + geometry heuristic
            int best_rot = poly_type.allowed_orientations[0];
            double best_score = -1.0;
            
            for (int angle_idx : poly_type.allowed_orientations) {
                auto it_bb = bounding_boxes.find({shape_id, angle_idx});
                if (it_bb == bounding_boxes.end()) continue;
                const BBox &bb = it_bb->second;
                double h = bb.y_max - bb.y_min;
                double w = bb.x_max - bb.x_min;
                double pheromone_factor = rotation_pheromones[item_id][angle_idx];
                
                // Prefer: strong pheromone, small height, small width (for strip packing)
                double geometry_score = 1.0 / (h * 0.7 + w * 0.3 + 1.0);
                double score = pow(pheromone_factor, alpha) * pow(geometry_score, beta);
                
                if (score > best_score) {
                    best_score = score;
                    best_rot = angle_idx;
                }
            }
            return best_rot;
        } else {
            // Exploration: probabilistic based on pheromones
            vector<double> probs;
            double sum = 0.0;
            for (int angle_idx : poly_type.allowed_orientations) {
                double p = rotation_pheromones[item_id][angle_idx];
                probs.push_back(p);
                sum += p;
            }
            
            if (sum < 1e-9) {
                uniform_int_distribution<int> dist(0, poly_type.allowed_orientations.size() - 1);
                return poly_type.allowed_orientations[dist(rng)];
            }
            
            double r = real_dist(rng) * sum;
            double cumulative = 0.0;
            for (size_t i = 0; i < probs.size(); ++i) {
                cumulative += probs[i];
                if (r <= cumulative) {
                    return poly_type.allowed_orientations[i];
                }
            }
            return poly_type.allowed_orientations.back();
        }
    }
    
    // Enhanced heuristic: combines area, compactness, and shape efficiency
    double get_heuristic_value(int item_id) {
        double area_component = item_area[item_id];
        double compactness = item_aspect_ratio[item_id]; // prefer square-ish shapes
        
        // Shape efficiency: 4*pi*area / perimeter^2 (circle = 1, irregular < 1)
        double perimeter = item_perimeter[item_id];
        double efficiency = (perimeter > 0.01) ? 
            (4.0 * M_PI * item_area[item_id]) / (perimeter * perimeter) : 1.0;
        
        // Combined heuristic: prioritize large, compact, efficient shapes
        return area_component * (1.0 + 0.5 * compactness + 0.3 * efficiency) + 1.0;
    }
    
    void evaporate_pheromones() {
        for (auto& row : pheromones) {
            for (auto& p : row) {
                p *= (1.0 - evaporation);
                if (p < 0.01) p = 0.01; // minimum pheromone level
            }
        }
        
        for (auto& row : rotation_pheromones) {
            for (auto& p : row) {
                p *= (1.0 - evaporation);
                if (p < 0.01) p = 0.01;
            }
        }
    }
    
    void deposit_pheromones(const vector<Gene>& solution, double width, double weight = 1.0) {
        double delta = weight * 10000.0 / (width + 1.0); // quality-based deposit
        
        // Cap pheromone levels to prevent premature convergence (max = 100x initial)
        double max_pheromone = 100.0;
        
        // Deposit on ordering edges
        for (size_t i = 0; i + 1 < solution.size(); ++i) {
            int from_item = solution[i].item_id;
            int to_item = solution[i + 1].item_id;
            pheromones[from_item][to_item] = min(max_pheromone, 
                                                  pheromones[from_item][to_item] + delta);
        }
        
        // Deposit on rotation choices
        for (const auto& gene : solution) {
            rotation_pheromones[gene.item_id][gene.rotation] = 
                min(max_pheromone, rotation_pheromones[gene.item_id][gene.rotation] + delta);
        }
    }
    
    // Enhanced local search: rotations + adjacent swaps + 2-opt moves
    vector<Gene> lightweight_local_search(const vector<Gene>& individual) {
        vector<Gene> current = individual;
        auto current_places = decode_solution_expensive(current);
        double current_width = calculate_width(current_places);
        
        bool improved = true;
        int max_iters = 25;
        int iter = 0;
        
        while (improved && iter < max_iters) {
            improved = false;
            iter++;
            
            // 1. Try rotation changes for up to 15 random items
            int n = (int)current.size();
            int rotation_tries = min(15, n);
            vector<int> indices(n);
            iota(indices.begin(), indices.end(), 0);
            shuffle(indices.begin(), indices.end(), rng);
            
            for (int t = 0; t < rotation_tries; ++t) {
                int idx = indices[t];
                int item_id = current[idx].item_id;
                int shape_id = item_to_type_id[item_id];
                const auto &poly_type = poly_type_map[shape_id];
                
                if (poly_type.allowed_orientations.size() <= 1) continue;
                
                int original_rot = current[idx].rotation;
                for (int angle_idx : poly_type.allowed_orientations) {
                    if (angle_idx == original_rot) continue;
                    
                    current[idx].rotation = angle_idx;
                    auto trial_places = decode_solution_expensive(current);
                    double trial_width = calculate_width(trial_places);
                    
                    if (trial_width < current_width - 1e-6) {
                        current_width = trial_width;
                        current_places.swap(trial_places);
                        original_rot = angle_idx;
                        improved = true;
                        break;
                    }
                }
                current[idx].rotation = original_rot;
            }
            
            if (improved) continue;
            
            // 2. Try adjacent swaps
            int swap_tries = min(12, n / 2);
            for (int t = 0; t < swap_tries && n > 1; ++t) {
                int i = rng() % (n - 1);
                swap(current[i], current[i + 1]);
                
                auto trial_places = decode_solution_expensive(current);
                double trial_width = calculate_width(trial_places);
                
                if (trial_width < current_width - 1e-6) {
                    current_width = trial_width;
                    current_places.swap(trial_places);
                    improved = true;
                } else {
                    swap(current[i], current[i + 1]);
                }
            }
            
            if (improved) continue;
            
            // 3. Try 2-opt moves (reverse subsequences)
            int two_opt_tries = min(8, n / 3);
            for (int t = 0; t < two_opt_tries && n > 3; ++t) {
                int i = rng() % (n - 2);
                int j = i + 2 + (rng() % min(8, n - i - 2));
                
                if (j >= n) continue;
                
                // Reverse segment [i, j]
                reverse(current.begin() + i, current.begin() + j + 1);
                
                auto trial_places = decode_solution_expensive(current);
                double trial_width = calculate_width(trial_places);
                
                if (trial_width < current_width - 1e-6) {
                    current_width = trial_width;
                    current_places.swap(trial_places);
                    improved = true;
                } else {
                    // revert
                    reverse(current.begin() + i, current.begin() + j + 1);
                }
            }
        }
        
        return current;
    }
    
    // Beam search decoder: explores top-K placement positions instead of greedy
    vector<Placement> decode_solution_beam(const vector<Gene>& individual, int beam_width = 3) {
        if (individual.empty()) return {};
        
        struct BeamState {
            vector<Placement> placements;
            double width;
            size_t next_idx;
        };
        
        vector<BeamState> beam;
        BeamState initial;
        initial.next_idx = 0;
        beam.push_back(initial);
        
        for (size_t idx = 0; idx < individual.size(); ++idx) {
            int current_id = individual[idx].item_id;
            int current_shape_id = item_to_type_id[current_id];
            const auto& poly_type = poly_type_map[current_shape_id];
            int current_rot = individual[idx].rotation;
            const BBox& current_bbox = bounding_boxes[{current_shape_id, current_rot}];
            
            vector<BeamState> new_beam;
            
            for (auto& state : beam) {
                vector<Point> candidate_positions;
                
                if (state.placements.empty()) {
                    // First item at origin
                    auto rotated = rotate_polygon(poly_type.vertices, current_rot);
                    double min_x = numeric_limits<double>::infinity();
                    double min_y = numeric_limits<double>::infinity();
                    for (const auto& v : rotated) {
                        min_x = min(min_x, v.x);
                        min_y = min(min_y, v.y);
                    }
                    candidate_positions.push_back(Point(-min_x, -min_y));
                } else {
                    // Generate candidates from NFPs
                    for (const auto& pl : state.placements) {
                        int placed_shape_id = item_to_type_id[pl.item_id];
                        auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                        auto it = nfp_library.find(nfp_key);
                        if (it == nfp_library.end()) continue;
                        
                        for (const auto& nfp_v : it->second.vertices) {
                            double cand_x = pl.x + nfp_v.x;
                            double cand_y = pl.y + nfp_v.y;
                            
                            if (cand_y + current_bbox.y_min >= 0 &&
                                cand_y + current_bbox.y_max <= sheet_height &&
                                cand_x + current_bbox.x_min >= 0) {
                                candidate_positions.push_back(Point(cand_x, cand_y));
                            }
                        }
                    }
                }
                
                // Sort candidates with diversity: not just leftmost, but also consider Y variation
                sort(candidate_positions.begin(), candidate_positions.end(),
                     [](const Point& a, const Point& b) {
                         // Prioritize X (leftmost), but break ties with Y diversity
                         if (abs(a.x - b.x) > 1e-9) return a.x < b.x;
                         return a.y < b.y;
                     });
                
                // Remove near-duplicates to increase diversity
                vector<Point> diverse_candidates;
                for (const auto& cand : candidate_positions) {
                    bool is_duplicate = false;
                    for (const auto& existing : diverse_candidates) {
                        if (abs(cand.x - existing.x) < 1.0 && abs(cand.y - existing.y) < 1.0) {
                            is_duplicate = true;
                            break;
                        }
                    }
                    if (!is_duplicate) {
                        diverse_candidates.push_back(cand);
                        if (diverse_candidates.size() >= beam_width * 3) break; // Keep 3x beam for better selection
                    }
                }
                
                int candidates_to_try = min(beam_width, (int)diverse_candidates.size());
                for (int k = 0; k < candidates_to_try; ++k) {
                    const auto& cand = diverse_candidates[k];
                    bool valid = true;
                    
                    // Check collision
                    for (const auto& pl : state.placements) {
                        int placed_shape_id = item_to_type_id[pl.item_id];
                        auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                        auto it = nfp_library.find(nfp_key);
                        if (it == nfp_library.end()) continue;
                        
                        const BBox& placed_bbox = bounding_boxes[{placed_shape_id, pl.rotation}];
                        
                        if (cand.x + current_bbox.x_min > pl.x + placed_bbox.x_max ||
                            cand.x + current_bbox.x_max < pl.x + placed_bbox.x_min ||
                            cand.y + current_bbox.y_min > pl.y + placed_bbox.y_max ||
                            cand.y + current_bbox.y_max < pl.y + placed_bbox.y_min) {
                            continue;
                        }
                        
                        if (is_point_inside_polygon(cand.x - pl.x, cand.y - pl.y, it->second)) {
                            valid = false;
                            break;
                        }
                    }
                    
                    if (valid) {
                        BeamState new_state = state;
                        new_state.placements.push_back({cand.x, cand.y, current_id, current_rot});
                        new_state.width = calculate_width(new_state.placements);
                        new_beam.push_back(new_state);
                    }
                }
            }
            
            // Keep best beam_width states
            sort(new_beam.begin(), new_beam.end(),
                 [](const BeamState& a, const BeamState& b) { return a.width < b.width; });
            
            if (new_beam.size() > beam_width) {
                new_beam.resize(beam_width);
            }
            
            beam = new_beam;
            if (beam.empty()) break; // Fallback to greedy if beam fails
        }
        
        return beam.empty() ? decode_solution(individual) : beam[0].placements;
    }
    
    // Helper: Line segment intersection test (for expensive decoder)
    bool line_segment_intersection(double x1, double y1, double x2, double y2,
                                   double x3, double y3, double x4, double y4,
                                   double& ix, double& iy) {
        double denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
        if (abs(denom) < 1e-10) return false; // parallel
        
        double t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom;
        double u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom;
        
        if (t >= -1e-9 && t <= 1.0 + 1e-9 && u >= -1e-9 && u <= 1.0 + 1e-9) {
            ix = x1 + t * (x2 - x1);
            iy = y1 + t * (y2 - y1);
            return true;
        }
        return false;
    }
    
    // EXPENSIVE decoder: 4 placement sources (NFP vertices, IFR, NFP-NFP intersections, NFP-IFR intersections)
    // This is the high-quality decoder that explores all possible candidate positions
    vector<Placement> decode_solution_expensive(const vector<Gene>& individual) {
        if (individual.empty()) return {};
        
        vector<Placement> placements;
        placements.reserve(individual.size());

        for (const auto& gene : individual) {
            int current_id = gene.item_id;
            int current_rot = gene.rotation;
            int current_shape_id = item_to_type_id[current_id];
            const auto& poly_type = poly_type_map[current_shape_id];
            const BBox& current_bbox = bounding_boxes[{current_shape_id, current_rot}];

            // Place first item at bottom-left
            if (placements.empty()) {
                auto rotated = rotate_polygon(poly_type.vertices, current_rot);
                double min_x = numeric_limits<double>::infinity();
                double min_y = numeric_limits<double>::infinity();
                for (const auto& v : rotated) {
                    min_x = min(min_x, v.x);
                    min_y = min(min_y, v.y);
                }
                placements.push_back({-min_x, -min_y, current_id, current_rot});
                continue;
            }

            // SOURCE 1: NFP vertices - standard positions from placed items
            vector<Point> candidate_positions;
            for (const auto& pl : placements) {
                int placed_shape_id = item_to_type_id[pl.item_id];
                auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                
                auto it = nfp_library.find(nfp_key);
                if (it == nfp_library.end()) continue;

                const NFPPolygon& nfp_poly = it->second;
                for (const auto& nfp_v : nfp_poly.vertices) {
                    double cand_x = pl.x + nfp_v.x;
                    double cand_y = pl.y + nfp_v.y;
                    
                    // Check boundaries
                    if (cand_x + current_bbox.x_min >= 0 &&
                        cand_y + current_bbox.y_min >= 0 &&
                        cand_y + current_bbox.y_max <= sheet_height) {
                        candidate_positions.push_back(Point(cand_x, cand_y));
                    }
                }
            }

            // SOURCE 2: IFR (Inner-Fit Rectangle) vertices - container boundary positions
            // Left wall (x = 0)
            {
                double left_x = -current_bbox.x_min;
                candidate_positions.push_back(Point(left_x, -current_bbox.y_min)); // bottom-left corner
                
                // Try y positions from existing NFP vertices (sliding along left wall)
                for (const auto& pl : placements) {
                    int placed_shape_id = item_to_type_id[pl.item_id];
                    auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                    auto it = nfp_library.find(nfp_key);
                    if (it == nfp_library.end()) continue;
                    
                    for (const auto& nfp_v : it->second.vertices) {
                        double cand_y = pl.y + nfp_v.y;
                        if (cand_y + current_bbox.y_min >= -1e-6 &&
                            cand_y + current_bbox.y_max <= sheet_height + 1e-6) {
                            candidate_positions.push_back(Point(left_x, cand_y));
                        }
                    }
                }
            }
            
            // Bottom wall (y = 0)
            {
                double bottom_y = -current_bbox.y_min;
                for (const auto& pl : placements) {
                    int placed_shape_id = item_to_type_id[pl.item_id];
                    auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                    auto it = nfp_library.find(nfp_key);
                    if (it == nfp_library.end()) continue;
                    
                    for (const auto& nfp_v : it->second.vertices) {
                        double cand_x = pl.x + nfp_v.x;
                        if (cand_x + current_bbox.x_min >= -1e-6) {
                            candidate_positions.push_back(Point(cand_x, bottom_y));
                        }
                    }
                }
            }
            
            // SOURCE 3: NFP-NFP intersections (only for smaller problems for performance)
            if (placements.size() <= 24) {
                vector<const NFPPolygon*> nfp_polys;
                vector<Point> nfp_offsets;
                
                for (const auto& pl : placements) {
                    int placed_shape_id = item_to_type_id[pl.item_id];
                    auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                    auto it = nfp_library.find(nfp_key);
                    if (it != nfp_library.end()) {
                        nfp_polys.push_back(&it->second);
                        nfp_offsets.push_back(Point(pl.x, pl.y));
                    }
                }
                
                // Check all pairs of NFP edges for intersections
                for (size_t i = 0; i < nfp_polys.size(); ++i) {
                    for (size_t j = i + 1; j < nfp_polys.size(); ++j) {
                        const NFPPolygon& nfp1 = *nfp_polys[i];
                        const NFPPolygon& nfp2 = *nfp_polys[j];
                        Point offset1 = nfp_offsets[i];
                        Point offset2 = nfp_offsets[j];
                        
                        for (size_t e1 = 0; e1 < nfp1.vertices.size(); ++e1) {
                            size_t e1_next = (e1 + 1) % nfp1.vertices.size();
                            double x1 = offset1.x + nfp1.vertices[e1].x;
                            double y1 = offset1.y + nfp1.vertices[e1].y;
                            double x2 = offset1.x + nfp1.vertices[e1_next].x;
                            double y2 = offset1.y + nfp1.vertices[e1_next].y;
                            
                            for (size_t e2 = 0; e2 < nfp2.vertices.size(); ++e2) {
                                size_t e2_next = (e2 + 1) % nfp2.vertices.size();
                                double x3 = offset2.x + nfp2.vertices[e2].x;
                                double y3 = offset2.y + nfp2.vertices[e2].y;
                                double x4 = offset2.x + nfp2.vertices[e2_next].x;
                                double y4 = offset2.y + nfp2.vertices[e2_next].y;
                                
                                double ix, iy;
                                if (line_segment_intersection(x1, y1, x2, y2, x3, y3, x4, y4, ix, iy)) {
                                    if (ix + current_bbox.x_min >= -1e-6 &&
                                        iy + current_bbox.y_min >= -1e-6 &&
                                        iy + current_bbox.y_max <= sheet_height + 1e-6) {
                                        candidate_positions.push_back(Point(ix, iy));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            
            // SOURCE 4: IFR-NFP intersections (boundary-NFP edge intersections)
            for (const auto& pl : placements) {
                int placed_shape_id = item_to_type_id[pl.item_id];
                auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                auto it = nfp_library.find(nfp_key);
                if (it == nfp_library.end()) continue;
                
                const NFPPolygon& nfp = it->second;
                
                // Intersection with left wall (x = -current_bbox.x_min)
                double left_x = -current_bbox.x_min;
                for (size_t e = 0; e < nfp.vertices.size(); ++e) {
                    size_t e_next = (e + 1) % nfp.vertices.size();
                    double x1 = pl.x + nfp.vertices[e].x;
                    double y1 = pl.y + nfp.vertices[e].y;
                    double x2 = pl.x + nfp.vertices[e_next].x;
                    double y2 = pl.y + nfp.vertices[e_next].y;
                    
                    if (abs(x2 - x1) > 1e-9) {
                        double t = (left_x - x1) / (x2 - x1);
                        if (t >= -1e-6 && t <= 1.0 + 1e-6) {
                            double iy = y1 + t * (y2 - y1);
                            if (iy + current_bbox.y_min >= -1e-6 &&
                                iy + current_bbox.y_max <= sheet_height + 1e-6) {
                                candidate_positions.push_back(Point(left_x, iy));
                            }
                        }
                    }
                }
                
                // Intersection with bottom wall (y = -current_bbox.y_min)
                double bottom_y = -current_bbox.y_min;
                for (size_t e = 0; e < nfp.vertices.size(); ++e) {
                    size_t e_next = (e + 1) % nfp.vertices.size();
                    double x1 = pl.x + nfp.vertices[e].x;
                    double y1 = pl.y + nfp.vertices[e].y;
                    double x2 = pl.x + nfp.vertices[e_next].x;
                    double y2 = pl.y + nfp.vertices[e_next].y;
                    
                    if (abs(y2 - y1) > 1e-9) {
                        double t = (bottom_y - y1) / (y2 - y1);
                        if (t >= -1e-6 && t <= 1.0 + 1e-6) {
                            double ix = x1 + t * (x2 - x1);
                            if (ix + current_bbox.x_min >= -1e-6) {
                                candidate_positions.push_back(Point(ix, bottom_y));
                            }
                        }
                    }
                }
            }
            
            // Remove duplicates
            {
                const double eps = 1e-6;
                vector<Point> unique_candidates;
                for (const auto& p : candidate_positions) {
                    bool is_duplicate = false;
                    for (const auto& u : unique_candidates) {
                        if (abs(p.x - u.x) < eps && abs(p.y - u.y) < eps) {
                            is_duplicate = true;
                            break;
                        }
                    }
                    if (!is_duplicate) {
                        unique_candidates.push_back(p);
                    }
                }
                candidate_positions = unique_candidates;
            }

            // Filter: remove positions inside any NFP interior
            vector<Point> valid_candidates;
            for (const auto& cand : candidate_positions) {
                bool inside_any_nfp = false;
                
                for (const auto& pl : placements) {
                    int placed_shape_id = item_to_type_id[pl.item_id];
                    auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                    auto it = nfp_library.find(nfp_key);
                    if (it == nfp_library.end()) continue;
                    
                    double trans_x = cand.x - pl.x;
                    double trans_y = cand.y - pl.y;
                    
                    if (is_point_inside_polygon(trans_x, trans_y, it->second)) {
                        inside_any_nfp = true;
                        break;
                    }
                }
                
                if (!inside_any_nfp) {
                    valid_candidates.push_back(cand);
                }
            }

            // Sort by leftmost-lowest (X-first for width minimization)
            sort(valid_candidates.begin(), valid_candidates.end(), 
                 [](const Point& a, const Point& b) {
                     if (abs(a.x - b.x) > 1e-9) return a.x < b.x;
                     return a.y < b.y;
                 });

            // Pick the best valid position
            double best_x = 999999.0, best_y = 0.0;
            if (!valid_candidates.empty()) {
                best_x = valid_candidates[0].x;
                best_y = valid_candidates[0].y;
            }

            placements.push_back({best_x, best_y, current_id, current_rot});
        }

        return placements;
    }

    // Cheap decoder: only NFP vertices (fast, lower quality)
    vector<Placement> decode_solution(const vector<Gene>& individual) {
        if (individual.empty()) return {};

        vector<Placement> placements;
        
        for (size_t idx = 0; idx < individual.size(); ++idx) {
            int current_id = individual[idx].item_id;
            int current_shape_id = item_to_type_id[current_id];
            const auto& poly_type = poly_type_map[current_shape_id];
            int current_rot = individual[idx].rotation;
            const BBox& current_bbox = bounding_boxes[{current_shape_id, current_rot}];

            if (idx == 0) {
                // First item at origin
                auto rotated = rotate_polygon(poly_type.vertices, current_rot);
                double min_x = numeric_limits<double>::infinity();
                double min_y = numeric_limits<double>::infinity();
                for (const auto& v : rotated) {
                    min_x = min(min_x, v.x);
                    min_y = min(min_y, v.y);
                }
                placements.push_back({-min_x, -min_y, current_id, current_rot});
                continue;
            }

            // Find leftmost bottom position
            vector<Point> candidate_positions;
            candidate_positions.reserve(200);
            
            for (const auto& pl : placements) {
                double placed_x = pl.x;
                double placed_y = pl.y;
                int placed_id = pl.item_id;
                int placed_rot = pl.rotation;

                int placed_shape_id = item_to_type_id[placed_id];
                auto nfp_key = make_tuple(placed_shape_id, placed_rot, current_shape_id, current_rot);

                auto it = nfp_library.find(nfp_key);
                if (it == nfp_library.end()) continue;

                const NFPPolygon& nfp_poly = it->second;

                for (const auto& nfp_v : nfp_poly.vertices) {
                    double cand_x = placed_x + nfp_v.x;
                    double cand_y = placed_y + nfp_v.y;

                    if (cand_y + current_bbox.y_min < 0 ||
                        cand_y + current_bbox.y_max > sheet_height ||
                        cand_x + current_bbox.x_min < 0) {
                        continue;
                    }

                    candidate_positions.push_back(Point(cand_x, cand_y));
                }
            }

            sort(candidate_positions.begin(), candidate_positions.end(), 
                 [](const Point& a, const Point& b) {
                if (abs(a.x - b.x) > 1e-9) return a.x < b.x;
                return a.y < b.y;
            });

            double best_x = 999999.0, best_y = 0.0;

            for (const auto& cand : candidate_positions) {
                bool is_valid = true;

                for (const auto& pl : placements) {
                    double placed_x = pl.x;
                    double placed_y = pl.y;
                    int placed_id = pl.item_id;
                    int placed_rot = pl.rotation;

                    int placed_shape_id = item_to_type_id[placed_id];
                    auto nfp_key = make_tuple(placed_shape_id, placed_rot, current_shape_id, current_rot);

                    auto it = nfp_library.find(nfp_key);
                    if (it == nfp_library.end()) continue;

                    const BBox& placed_bbox = bounding_boxes[{placed_shape_id, placed_rot}];

                    double p_min_x = placed_x + placed_bbox.x_min;
                    double p_max_x = placed_x + placed_bbox.x_max;
                    double p_min_y = placed_y + placed_bbox.y_min;
                    double p_max_y = placed_y + placed_bbox.y_max;

                    double c_min_x = cand.x + current_bbox.x_min;
                    double c_max_x = cand.x + current_bbox.x_max;
                    double c_min_y = cand.y + current_bbox.y_min;
                    double c_max_y = cand.y + current_bbox.y_max;

                    if (c_min_x > p_max_x || c_max_x < p_min_x || 
                        c_min_y > p_max_y || c_max_y < p_min_y) {
                        continue;
                    }

                    double trans_x = cand.x - placed_x;
                    double trans_y = cand.y - placed_y;

                    if (is_point_inside_polygon(trans_x, trans_y, it->second)) {
                        is_valid = false;
                        break;
                    }
                }

                if (is_valid) {
                    best_x = cand.x;
                    best_y = cand.y;
                    break;
                }
            }

            placements.push_back({best_x, best_y, current_id, current_rot});
        }

        return placements;
    }
    
    double calculate_width(const vector<Placement>& placements) {
        if (placements.empty()) return 1e12;

        double max_x = -numeric_limits<double>::infinity();
        for (const auto& p : placements) {
            if (p.x > 9e8) {
                return 1e12;
            }
            int shape_id = item_to_type_id[p.item_id];
            const BBox& bbox = bounding_boxes[{shape_id, p.rotation}];
            max_x = max(max_x, p.x + bbox.x_max);
        }
        return max_x;
    }
    
    void write_solution(const vector<Placement>& placements, const string& filename, ostream& log = cout) {
        ofstream out(filename);
        out << placements.size() << "\n";
        for (const auto& p : placements) {
            out << p.x << " " << p.y << " " << p.item_id << " " << p.rotation << "\n";
        }
        out.close();
        log << "ACO solution written to " << filename << endl;
    }
};

#endif  // ACO_SOLVER_CPP

