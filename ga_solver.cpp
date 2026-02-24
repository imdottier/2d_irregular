#ifndef GA_WITH_REAL_LAYER_CPP
#define GA_WITH_REAL_LAYER_CPP

#include <iostream>
#include <vector>
#include <map>
#include <unordered_map>
#include <tuple>
#include <string>
#include <cmath>
#include <algorithm>
#include <random>
#include <fstream>
#include <sstream>
#include <limits>
#include <set>
#include </usr/include/nlohmann/json.hpp> // nlohmann/json - you'll need to install this
#include <unordered_set>
#include <deque>

using json = nlohmann::json;
using namespace std;

// Type aliases for clarity
struct Point {
    double x, y;
    Point(double x = 0, double y = 0) : x(x), y(y) {}
};

struct BBox {
    double x_min, y_min, x_max, y_max;
};

struct Gene {
    int item_id;
    int rotation; // rotation index (0,1,2,3)
};

struct Placement {
    double x, y;
    int item_id;
    int rotation;
};

// Polygon Type definition
struct PolygonType {
    int shape_id;
    vector<Point> vertices;
    vector<int> allowed_orientations;
};

// NFP Polygon with precomputed data for fast point-in-polygon
struct NFPPolygon {
    vector<Point> vertices;
    vector<double> x1, y1, x2, y2; // Precomputed for ray casting
    
    void prepare() {
        int n = vertices.size();
        x1.resize(n); y1.resize(n);
        x2.resize(n); y2.resize(n);
        
        for (int i = 0; i < n; i++) {
            x1[i] = vertices[i].x;
            y1[i] = vertices[i].y;
            x2[i] = vertices[(i + 1) % n].x;
            y2[i] = vertices[(i + 1) % n].y;
        }
    }
};

// Thread-local random number generator (ensures thread-safety in parallel batch processing)
// Each thread gets its own RNG instance to avoid race conditions
thread_local mt19937 rng;

// Rotate polygon by angle_idx (0=0°, 1=90°, 2=180°, 3=270°)
vector<Point> rotate_polygon(const vector<Point>& vertices, int angle_idx) {
    double angle_rad = angle_idx * M_PI / 2.0;
    double cos_a = cos(angle_rad);
    double sin_a = sin(angle_rad);
    
    vector<Point> rotated;
    for (const auto& p : vertices) {
        double new_x = p.x * cos_a - p.y * sin_a;
        double new_y = p.x * sin_a + p.y * cos_a;
        rotated.push_back(Point(new_x, new_y));
    }
    return rotated;
}

// Point-in-polygon test using ray casting
bool is_point_inside_polygon(double x, double y, const NFPPolygon& poly) {
    int crossings = 0;
    int n = poly.vertices.size();
    
    for (int i = 0; i < n; i++) {
        if ((poly.y1[i] > y) != (poly.y2[i] > y)) {
            double x_intersect = (poly.x2[i] - poly.x1[i]) * (y - poly.y1[i]) / 
                                 (poly.y2[i] - poly.y1[i] + 1e-12) + poly.x1[i];
            if (x < x_intersect) {
                crossings++;
            }
        }
    }
    return (crossings % 2) == 1;
}

// Hash function for tuple<int,int,int,int> to use with unordered_map
struct TupleHash {
    size_t operator()(const tuple<int,int,int,int>& t) const {
        auto h1 = hash<int>{}(get<0>(t));
        auto h2 = hash<int>{}(get<1>(t));
        auto h3 = hash<int>{}(get<2>(t));
        auto h4 = hash<int>{}(get<3>(t));
        return h1 ^ (h2 << 1) ^ (h3 << 2) ^ (h4 << 3);
    }
};

// Hash function for pair<int,int> to use with unordered_map
struct PairHash {
    size_t operator()(const pair<int,int>& p) const {
        auto h1 = hash<int>{}(p.first);
        auto h2 = hash<int>{}(p.second);
        return h1 ^ (h2 << 1);
    }
};

// Genetic Algorithm Solver
class GeneticAlgorithmSolver2 {
private:
    vector<PolygonType> polygon_types;
    map<int, int> quantities;
    double sheet_height;
    int population_size;
    double mutation_rate;
    double crossover_rate;
    int generations;
    int elitism;

    map<int, PolygonType> poly_type_map;
    vector<int> item_to_type_id;
    int n_items;

    // NFP library: map from (static_id, static_rot, orbit_id, orbit_rot) to NFPPolygon
    unordered_map<tuple<int,int,int,int>, NFPPolygon, TupleHash> nfp_library;

    // Bounding boxes: map from (shape_id, rotation) to BBox
    unordered_map<pair<int,int>, BBox, PairHash> bounding_boxes;

    // Add this helper function to check if a placement is valid
    bool is_placement_feasible(const vector<Placement>& placements) {
        // Check if any placement is at invalid position
        for (const auto& p : placements) {
            if (p.x > 99999.0) return false;
        }
        
        // Check for overlaps between all pairs of placements
        for (size_t i = 0; i < placements.size(); i++) {
            const auto& p1 = placements[i];
            int shape1_id = item_to_type_id[p1.item_id];
            
            for (size_t j = i + 1; j < placements.size(); j++) {
                const auto& p2 = placements[j];
                int shape2_id = item_to_type_id[p2.item_id];
                
                // Get NFP key
                auto nfp_key = make_tuple(shape1_id, p1.rotation, shape2_id, p2.rotation);
                auto it = nfp_library.find(nfp_key);
                if (it == nfp_library.end()) continue;
                
                // Check if p2's reference point is inside NFP of p1
                double trans_x = p2.x - p1.x;
                double trans_y = p2.y - p1.y;
                
                if (is_point_inside_polygon(trans_x, trans_y, it->second)) {
                    return false;  // Overlap detected!
                }
            }
        }
        
        return true;  // No overlaps
    }

    // Helper: Line segment intersection with robust epsilon handling
    bool line_segment_intersection(
        double x1, double y1, double x2, double y2,  // Line 1
        double x3, double y3, double x4, double y4,  // Line 2
        double& ix, double& iy) {                    // Output intersection point
        
        const double eps = 1e-9;
        
        double denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
        if (abs(denom) < eps) return false; // Parallel or coincident
        
        double t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom;
        double u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom;
        
        // Check if intersection is within both segments (with epsilon tolerance)
        if (t >= -eps && t <= 1.0 + eps && u >= -eps && u <= 1.0 + eps) {
            ix = x1 + t * (x2 - x1);
            iy = y1 + t * (y2 - y1);
            return true;
        }
        return false;
    }

    // CHEAP DECODER: Only NFP vertices (fast, used during GA evolution)
    vector<Placement> decode_solution_cheap(const vector<Gene>& individual) {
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

            // Collect candidate positions from NFP vertices ONLY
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

            // Filter candidates: remove positions inside any NFP interior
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

            // Sort by leftmost-lowest
            sort(valid_candidates.begin(), valid_candidates.end(), 
                 [](const Point& a, const Point& b) {
                     if (abs(a.x - b.x) > 1e-9) return a.x < b.x;
                     return a.y < b.y;
                 });

            // Pick the leftmost-lowest valid position
            double best_x = 999999.0, best_y = 0.0;
            if (!valid_candidates.empty()) {
                best_x = valid_candidates[0].x;
                best_y = valid_candidates[0].y;
            }

            placements.push_back({best_x, best_y, current_id, current_rot});
        }

        return placements;
    }

    // Helper: build one heuristic individual given an ordering of item indices
    vector<Gene> build_heuristic_individual_from_order(const vector<int>& order) {
        vector<Gene> indiv;
        indiv.reserve(order.size());
        for (int item_idx : order) {
            int shape_id = item_to_type_id[item_idx];
            const auto &poly_type = poly_type_map[shape_id];
            int best_rot = 0;
            double best_height = numeric_limits<double>::infinity();
            if (!poly_type.allowed_orientations.empty()) {
                for (int angle_idx : poly_type.allowed_orientations) {
                    auto it_bb = bounding_boxes.find({shape_id, angle_idx});
                    if (it_bb == bounding_boxes.end()) continue;
                    const BBox &bb = it_bb->second;
                    double h = bb.y_max - bb.y_min;
                    if (h < best_height) {
                        best_height = h;
                        best_rot = angle_idx;
                    }
                }
            }
            // assign a random row for this gene
            Gene g{item_idx, best_rot};
            indiv.push_back(g);
        }
        return indiv;
    }

    // Strong perturbation used by ILS: shuffle a random subset of positions and randomize some rotations
    vector<Gene> ils_perturb(const vector<Gene>& base) {
        vector<Gene> pert = base;
        int n = (int)pert.size();
        if (n <= 1) return pert;

        // choose ~30% of positions to perturb
        int k = max(1, n * 3 / 10);
        vector<int> idx(n);
        iota(idx.begin(), idx.end(), 0);
        shuffle(idx.begin(), idx.end(), rng);
        idx.resize(k);

        // shuffle the selected genes among themselves
        vector<Gene> subset;
        subset.reserve(k);
        for (int id : idx) subset.push_back(pert[id]);
        shuffle(subset.begin(), subset.end(), rng);
        for (int i = 0; i < k; ++i) pert[idx[i]] = subset[i];

        // randomly change rotation for a few of them
        for (int i = 0; i < k; ++i) {
            int pos = idx[i];
            int item_id = pert[pos].item_id;
            int shape_id = item_to_type_id[item_id];
            const auto &poly_type = poly_type_map[shape_id];
            if (!poly_type.allowed_orientations.empty()) {
                uniform_int_distribution<int> rd(0, (int)poly_type.allowed_orientations.size() - 1);
                pert[pos].rotation = poly_type.allowed_orientations[rd(rng)];
            }
        }

        return pert;
    }

    // Large-neighborhood destroy–repair mutation:
    // remove K genes and reinsert them one by one at positions that minimize width.
    // Uses EXPENSIVE decoder for high-quality placement
    vector<Gene> destroy_repair(const vector<Gene>& individual_base) {
        vector<Gene> individual = individual_base;
        int n = (int)individual.size();
        if (n <= 2) return individual;

        // choose K ~= 15% of positions (at least 2)
        int K = max(2, n * 15 / 100);
        if (K >= n) K = n - 1;

        vector<int> idx(n);
        iota(idx.begin(), idx.end(), 0);
        shuffle(idx.begin(), idx.end(), rng);
        idx.resize(K);
        sort(idx.begin(), idx.end());

        // extract removed genes
        vector<Gene> removed;
        removed.reserve(K);
        // erase from back to front to keep indices valid
        for (int i = K - 1; i >= 0; --i) {
            int pos = idx[i];
            removed.push_back(individual[pos]);
            individual.erase(individual.begin() + pos);
        }
        // now reinsert each removed gene greedily
        reverse(removed.begin(), removed.end()); // arbitrary order

        for (const auto &g : removed) {
            double best_width = numeric_limits<double>::infinity();
            int best_pos = 0;
            // try all insertion positions
            for (int pos = 0; pos <= (int)individual.size(); ++pos) {
                vector<Gene> cand = individual;
                cand.insert(cand.begin() + pos, g);
                double w = calculate_width(decode_solution_expensive(cand));  // EXPENSIVE decoder
                if (w < best_width - 1e-6) {
                    best_width = w;
                    best_pos = pos;
                }
            }
            individual.insert(individual.begin() + best_pos, g);
        }
        return individual;
    }

    vector<Gene> window_local_search(const vector<Gene>& start) {
        vector<Gene> current = start;
        double current_width = calculate_width(decode_solution_expensive(current));  // EXPENSIVE decoder
        bool improved = true;
        const int W = 10;  // Increased window size for better local exploration
        const int max_tries = 15; // More random permutations per window

        while (improved) {
            improved = false;
            int n = (int)current.size();
            for (int s = 0; s + W <= n; ++s) {
                vector<Gene> window(current.begin() + s, current.begin() + s + W);
                for (int t = 0; t < max_tries; ++t) {
                    shuffle(window.begin(), window.end(), rng);
                    vector<Gene> cand = current;
                    for (int i = 0; i < W; ++i) cand[s + i] = window[i];
                    double cand_width = calculate_width(decode_solution_expensive(cand));  // EXPENSIVE decoder
                    if (cand_width < current_width - 1e-6) {
                        current.swap(cand);
                        current_width = cand_width;
                        improved = true;
                        break;
                    }
                }
                if (improved) break; // restart scanning from start
            }
        }
        return current;
    }

    // // ILS metaheuristic starting from a single individual
    // vector<Gene> iterated_local_search(const vector<Gene>& start, ostream& log) {
    //     // initial local search
    //     vector<Gene> best = final_local_search(start);
    //     auto best_places = decode_solution_expensive(best);  // EXPENSIVE decoder
    //     double best_width = calculate_width(best_places);

    //     vector<Gene> current = best;
    //     double current_width = best_width;

    //     const int max_ils_iters = 40;  // outer ILS iterations
    //     const int max_no_improve = 10; // early stop if stuck
    //     int no_improve = 0;

    //     for (int it = 0; it < max_ils_iters && no_improve < max_no_improve; ++it) {
    //         // 1) strong perturbation of current best
    //         vector<Gene> pert = ils_perturb(best);

    //         // 2) local search from perturbed solution
    //         vector<Gene> loc = final_local_search(pert);
    //         auto loc_places = decode_solution_expensive(loc);  // EXPENSIVE decoder
    //         double loc_width = calculate_width(loc_places);

    //         if (loc_width + 1e-6 < best_width) {
    //             best.swap(loc);
    //             best_places.swap(loc_places);
    //             best_width = loc_width;
    //             no_improve = 0;
    //             log << "  [ILS] improved width to " << best_width << " at iteration " << it << endl;
    //         } else {
    //             no_improve++;
    //         }
    //     }

    //     return best;
    // }

public:
    // Individual structure with dual fitness tracking
    struct Individual {
        vector<Gene> genes;
        double fitness_cheap;
        double fitness_expensive;  // -1 = not computed
    };
    
    // GA parameter bundle and adaptive selection logic moved from BatchSolver
    struct GAParams {
        int population_size;
        int generations;
        double mutation_rate;
        double crossover_rate;
        int elitism;
    };
    
    static GAParams get_params_for_items(int n_items) {
        GAParams params;
        params.crossover_rate = 0.65;  // Keep crossover constant
        params.elitism = 5;           // Keep elitism constant
        
        if (n_items < 33) {
            params.population_size = 150;
            params.generations = 30;
            params.mutation_rate = 0.4;
        } else if (n_items < 66) {
            // Medium instances (swim=48): balance exploration vs exploitation
            params.population_size = 50;  // Reduced from 200 to allow more generations
            params.generations = 30;       // Increased from 50 for better convergence
            params.mutation_rate = 0.45;   // Slightly lower for more refinement
        } else {  // Heavy duty (e.g., shirts, trousers)
            params.population_size = 30;
            params.generations = 30;
            params.mutation_rate = 0.25;    // High mutation (maintain diversity with small pop)
        }
        return params;
    }
    
    GeneticAlgorithmSolver2(
        const vector<PolygonType>& poly_types,
        const map<int, int>& quants,
        double height,
        int pop_size = 50,
        double mut_rate = 0.1,
        double cross_rate = 0.7,
        int gens = 1000,
        int elit = 5,
        int seed = 42
    ) : polygon_types(poly_types), quantities(quants), sheet_height(height),
        population_size(pop_size), mutation_rate(mut_rate), crossover_rate(cross_rate),
        generations(gens), elitism(elit) {
        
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
        
        log << "Loaded " << nfp_library.size() << " NFPs" << endl;
    }

    vector<Gene> tournament_selection(const vector<Individual>& population) {
        uniform_int_distribution<int> dist(0, population.size() - 1);
        vector<int> tournament_indices;
        for (int i = 0; i < 3; i++) {
            tournament_indices.push_back(dist(rng));
        }
        
        int best_idx = tournament_indices[0];
        for (int idx : tournament_indices) {
            // Use expensive fitness for comparison (all individuals have this in pure expensive GA)
            if (population[idx].fitness_expensive > population[best_idx].fitness_expensive) {
                best_idx = idx;
            }
        }
        return population[best_idx].genes;
    }
    
    vector<Gene> crossover(const vector<Gene>& parent1, const vector<Gene>& parent2) {
        // Current: OX-like crossover
        uniform_real_distribution<double> real_dist(0.0, 1.0);
        if (real_dist(rng) > crossover_rate) {
            return parent1;
        }
        
        int n = parent1.size();
        uniform_int_distribution<int> dist(0, n - 1);
        int i = dist(rng), j = dist(rng);
        if (i > j) swap(i, j);
        
        vector<Gene> child(n, {-1, 0});
        vector<bool> is_in_segment(n + 1, false);
        
        // Copy segment from parent1
        for (int k = i; k < j; k++) {
            child[k] = parent1[k];
            is_in_segment[child[k].item_id] = true;
        }

        int current_pos = 0;
        
        // Fill remaining from parent2
        for (const auto& gene : parent2) {
            if (is_in_segment[gene.item_id])
                continue;

            while (current_pos >= i && current_pos < j) {
                current_pos++;
            }
            
            if (current_pos < n) {
                child[current_pos] = gene;
                current_pos++;
            }
        }
        
        return child;
    }

    vector<Placement> solve(const string& output_file, ostream& log = cout) {
        // Initialize population with dual fitness tracking
        // fitness_expensive = -1 means not yet computed
        cout << "Using " << population_size << " individuals" << endl;

        vector<Individual> population(population_size);

        // Build base permutation of item indices
        vector<int> base_order(n_items);
        for (int i = 0; i < n_items; ++i) base_order[i] = i;

        // Precompute simple per-item metrics AT BEST ROTATION (minimum height)
        // This matches what build_heuristic_individual_from_order does
        vector<double> item_area(n_items, 0.0);
        vector<double> item_height(n_items, 0.0);
        vector<double> item_width(n_items, 0.0);
        vector<double> item_perimeter(n_items, 0.0);
        vector<double> item_irregularity(n_items, 0.0);    // (convex_hull_area - shape_area) / convex_hull_area
        vector<double> item_rectangularity(n_items, 0.0);  // shape_area / bbox_area
        
        log << "Precomputing item metrics at best rotations..." << endl;

        for (int item_idx = 0; item_idx < n_items; ++item_idx) {
            int shape_id = item_to_type_id[item_idx];
            const auto &poly_type = poly_type_map[shape_id];
            
            // Find best rotation (minimum height) - same logic as build_heuristic_individual_from_order
            int best_rot = 0;
            double best_height = numeric_limits<double>::infinity();
            if (!poly_type.allowed_orientations.empty()) {
                for (int angle_idx : poly_type.allowed_orientations) {
                    auto it_bb = bounding_boxes.find({shape_id, angle_idx});
                    if (it_bb == bounding_boxes.end()) continue;
                    const BBox &bb = it_bb->second;
                    double h = bb.y_max - bb.y_min;
                    if (h < best_height) {
                        best_height = h;
                        best_rot = angle_idx;
                    }
                }
            }
            
            // Now compute all metrics at this best rotation
            auto rotated = rotate_polygon(poly_type.vertices, best_rot);
            
            if (rotated.size() >= 3) {
                // polygon area and perimeter
                double A = 0.0;
                double P = 0.0;
                for (size_t k = 0, m = rotated.size(); k < m; ++k) {
                    size_t kk = (k + 1) % m;
                    A += rotated[k].x * rotated[kk].y - rotated[kk].x * rotated[k].y;
                    double dx = rotated[kk].x - rotated[k].x;
                    double dy = rotated[kk].y - rotated[k].y;
                    P += sqrt(dx * dx + dy * dy);
                }
                item_area[item_idx] = fabs(A) * 0.5;
                item_perimeter[item_idx] = P;
                
                // Compute convex hull area for irregularity
                auto compute_convex_hull = [](vector<Point> pts) -> vector<Point> {
                    if (pts.size() < 3) return pts;
                    
                    // Find leftmost point
                    int leftmost = 0;
                    for (size_t i = 1; i < pts.size(); ++i) {
                        if (pts[i].x < pts[leftmost].x || 
                            (pts[i].x == pts[leftmost].x && pts[i].y < pts[leftmost].y)) {
                            leftmost = i;
                        }
                    }
                    
                    vector<Point> hull;
                    int current = leftmost;
                    do {
                        hull.push_back(pts[current]);
                        int next = (current + 1) % pts.size();
                        
                        for (size_t i = 0; i < pts.size(); ++i) {
                            if (i == current) continue;
                            double cross = (pts[next].x - pts[current].x) * (pts[i].y - pts[current].y) -
                                          (pts[next].y - pts[current].y) * (pts[i].x - pts[current].x);
                            if (cross < 0) next = i;
                        }
                        current = next;
                    } while (current != leftmost && hull.size() < pts.size() + 1);
                    
                    return hull;
                };
                
                auto hull = compute_convex_hull(rotated);
                double hull_area = 0.0;
                for (size_t k = 0, m = hull.size(); k < m; ++k) {
                    size_t kk = (k + 1) % m;
                    hull_area += hull[k].x * hull[kk].y - hull[kk].x * hull[k].y;
                }
                hull_area = fabs(hull_area) * 0.5;
                
                if (hull_area > 1e-6) {
                    item_irregularity[item_idx] = (hull_area - item_area[item_idx]) / hull_area;
                } else {
                    item_irregularity[item_idx] = 0.0;
                }
            }
            
            // Width/Height/Rectangularity at best rotation
            auto it_bb = bounding_boxes.find({shape_id, best_rot});
            if (it_bb != bounding_boxes.end()) {
                const BBox &bb = it_bb->second;
                item_width[item_idx] = bb.x_max - bb.x_min;
                item_height[item_idx] = bb.y_max - bb.y_min;
                
                double bbox_area = item_width[item_idx] * item_height[item_idx];
                if (bbox_area > 1e-6) {
                    item_rectangularity[item_idx] = item_area[item_idx] / bbox_area;
                } else {
                    item_rectangularity[item_idx] = 1.0;
                }
            }
        }

        log << "Successfully precomputed metrics for " << n_items << " items." << endl;

        // Prepare a few heuristic orders
        vector<vector<int>> heuristic_orders;

        // 1) by decreasing area
        {
            vector<int> order = base_order;
            sort(order.begin(), order.end(), [&](int a, int b) {
                return item_area[a] > item_area[b];
            });
            heuristic_orders.push_back(order);
        }

        // 2) by decreasing height
        {
            vector<int> order = base_order;
            sort(order.begin(), order.end(), [&](int a, int b) {
                return item_height[a] > item_height[b];
            });
            heuristic_orders.push_back(order);
        }

        // 3) by decreasing width
        {
            vector<int> order = base_order;
            sort(order.begin(), order.end(), [&](int a, int b) {
                return item_width[a] > item_width[b];
            });
            heuristic_orders.push_back(order);
        }
        
        // 4) by decreasing perimeter (length)
        {
            vector<int> order = base_order;
            sort(order.begin(), order.end(), [&](int a, int b) {
                return item_perimeter[a] > item_perimeter[b];
            });
            heuristic_orders.push_back(order);
        }
        
        // 5) by increasing irregularity (more regular shapes first - better for packing)
        {
            vector<int> order = base_order;
            sort(order.begin(), order.end(), [&](int a, int b) {
                return item_irregularity[a] < item_irregularity[b];
            });
            heuristic_orders.push_back(order);
        }
        
        // 6) by decreasing rectangularity (more rectangular shapes first)
        {
            vector<int> order = base_order;
            sort(order.begin(), order.end(), [&](int a, int b) {
                return item_rectangularity[a] > item_rectangularity[b];
            });
            heuristic_orders.push_back(order);
        }

        // 7) by shape_id grouping, then decreasing area within group
        {
            vector<int> order = base_order;
            sort(order.begin(), order.end(), [&](int a, int b) {
                int sa = item_to_type_id[a];
                int sb = item_to_type_id[b];
                if (sa != sb) return sa < sb;
                return item_area[a] > item_area[b];
            });
            heuristic_orders.push_back(order);
        }

        int pop_idx = 0;
        // Insert heuristic individuals at the front of the population
        // Strategy: First add base version of ALL heuristics, then add variants
        int heuristic_target = min((int)(population_size * 0.2), 75); // 25% of population or max 75
        
        // Phase 1: Add one base individual from each heuristic (deterministic best rotation)
        vector<vector<Gene>> base_heuristics;
        for (const auto &order : heuristic_orders) {
            if (pop_idx >= heuristic_target) break;
            auto indiv = build_heuristic_individual_from_order(order);
            population[pop_idx++] = {indiv, -1.0, -1.0};  // Will evaluate with expensive decoder later
            base_heuristics.push_back(indiv);  // Save for creating variants
        }
        
        // Phase 2: Add randomized variants of the heuristics we added
        int variants_per_heuristic = max(1, (heuristic_target - pop_idx) / (int)base_heuristics.size());
        for (size_t h = 0; h < base_heuristics.size() && pop_idx < heuristic_target; ++h) {
            const auto &order = heuristic_orders[h];
            for (int v = 0; v < variants_per_heuristic && pop_idx < heuristic_target; ++v) {
                vector<Gene> variant;
                variant.reserve(order.size());
                for (int item_idx : order) {
                    int shape_id = item_to_type_id[item_idx];
                    const auto &poly_type = poly_type_map[shape_id];
                    int rot = 0;
                    if (!poly_type.allowed_orientations.empty()) {
                        uniform_int_distribution<int> dist(0, (int)poly_type.allowed_orientations.size() - 1);
                        rot = poly_type.allowed_orientations[dist(rng)];
                    }
                    variant.push_back({item_idx, rot});
                }
                population[pop_idx++] = {variant, -1.0, -1.0};  // Will evaluate with expensive decoder later
            }
        }

        cout << "Initialized population with " << pop_idx 
             << " heuristic individuals (" << base_heuristics.size() 
             << " base + " << (pop_idx - base_heuristics.size()) 
             << " variants) out of " << population_size << endl;

        // Fill the rest with random individuals
        for (int i = pop_idx; i < population_size; i++) {
            auto individual = init_individual();
            population[i] = {individual, -1.0, -1.0};  // Will evaluate with expensive decoder later
        }
        
        // Evolution loop - Pure expensive GA with GCS-inspired enhancements
        double global_best_fitness = -numeric_limits<double>::infinity();
        vector<Gene> global_best_individual;
        int gens_no_improve = 0;  // Track stagnation for adaptive LS trigger
        double prev_best_fitness = -numeric_limits<double>::infinity();
        
        // Evaluate all initial population with expensive decoder
        for (int i = 0; i < population_size; i++) {
            auto places = decode_solution_expensive(population[i].genes);
            population[i].fitness_expensive = calculate_fitness(places);
            population[i].fitness_cheap = population[i].fitness_expensive;  // Keep same for consistency
        }
        
        for (int gen = 0; gen < generations; gen++) {
            // Sort by expensive fitness
            sort(population.begin(), population.end(), 
                 [](const Individual& a, const Individual& b) { 
                     return a.fitness_expensive > b.fitness_expensive; 
                 });
            
            // Create new population: elites + offspring
            vector<Individual> new_pop;
            
            // ADAPTIVE LOCAL SEARCH TRIGGER (Enhancement #4)
            // Intensive LS when stuck (3+ gens no improve), lightweight LS periodically
            // BUT: Don't do ANY LS on last generation (keep best solution intact for final LS)
            
            // bool do_intensive_ls = false;
            // bool do_periodic_ls = false;
            // bool do_local_search = false;
            
            bool do_intensive_ls = (gens_no_improve % 4 == 0) && (gen < generations - 1) && (gens_no_improve > 0);
            bool do_periodic_ls = false;
            bool do_local_search = do_intensive_ls || do_periodic_ls;
            
            if (do_intensive_ls) {
                log << "  [ADAPTIVE LS] Detected stagnation - applying intensive local search" << endl;
            }
            
            // Preserve elites (with adaptive local search)
            for (int i = 0; i < elitism && i < population.size(); i++) {
                Individual elite = population[i];
                double original_fitness = elite.fitness_expensive;  // Track original fitness
                
                if (do_local_search) {
                    if (do_intensive_ls && i == 0) {
                        // INTENSIVE: Strong perturbation + rotation fix on best elite only when stuck
                        // (Never runs on last generation due to condition above)
                        
                        // ESCAPE MECHANISM: When severely stuck (20+ gens), apply sequence perturbation
                        if (gens_no_improve >= 10) {
                            elite.genes = ils_perturb(elite.genes);  // 30% shuffle to escape ordering trap
                        }
                        
                        // Quick rotation fix on all items
                        auto elite_places = decode_solution_expensive(elite.genes);
                        double current_width = calculate_width(elite_places);
                        
                        for (int idx = 0; idx < elite.genes.size(); ++idx) {
                            int item_id = elite.genes[idx].item_id;
                            int shape_id = item_to_type_id[item_id];
                            const auto &poly_type = poly_type_map[shape_id];
                            if (poly_type.allowed_orientations.size() <= 1) continue;

                            int original_rot = elite.genes[idx].rotation;
                            bool found_improvement = false;
                            
                            for (int angle_idx : poly_type.allowed_orientations) {
                                if (angle_idx == original_rot) continue;
                                
                                elite.genes[idx].rotation = angle_idx;
                                auto trial_places = decode_solution_expensive(elite.genes);
                                double trial_width = calculate_width(trial_places);
                                
                                if (trial_width < current_width - 1e-6) {
                                    current_width = trial_width;
                                    elite_places = trial_places;
                                    found_improvement = true;
                                    break;  // First improvement
                                }
                            }
                            
                            if (!found_improvement) {  // FIX: Only restore if no improvement found
                                elite.genes[idx].rotation = original_rot;
                            }
                        }
                        
                        double new_fitness = calculate_fitness(elite_places);
                        
                        // CRITICAL FIX: Only accept LS result if it actually improved!
                        if (new_fitness > original_fitness + 1e-6) {
                            elite.fitness_expensive = new_fitness;
                            elite.fitness_cheap = new_fitness;
                            log << "  [INTENSIVE LS] Elite 0 improved: " << -original_fitness 
                                << " -> " << -new_fitness << endl;
                        } else {
                            // Reject LS changes - keep original elite unchanged
                            elite = population[i];
                            log << "  [INTENSIVE LS] Elite 0 not improved - keeping original" << endl;
                        }
                    } else {
                        // LIGHTWEIGHT: Rotation fix on first 10 items only
                        auto elite_places = decode_solution_expensive(elite.genes);
                        double current_width = calculate_width(elite_places);
                        
                        for (int idx = 0; idx < elite.genes.size(); ++idx) {
                            int item_id = elite.genes[idx].item_id;
                            int shape_id = item_to_type_id[item_id];
                            const auto &poly_type = poly_type_map[shape_id];
                            if (poly_type.allowed_orientations.size() <= 1) continue;

                            int original_rot = elite.genes[idx].rotation;
                            
                            for (int angle_idx : poly_type.allowed_orientations) {
                                if (angle_idx == original_rot) continue;
                                
                                elite.genes[idx].rotation = angle_idx;
                                auto trial_places = decode_solution_expensive(elite.genes);
                                double trial_width = calculate_width(trial_places);
                                
                                if (trial_width < current_width - 1e-6) {
                                    current_width = trial_width;
                                    elite_places = trial_places;
                                    break;  // First improvement
                                }
                            }
                            
                            if (elite.genes[idx].rotation != original_rot) continue;  // Found improvement
                            elite.genes[idx].rotation = original_rot;  // Restore if no improvement
                        }
                        
                        double new_fitness = calculate_fitness(elite_places);
                        
                        // CRITICAL FIX: Only accept LS result if it actually improved!
                        if (new_fitness > original_fitness + 1e-6) {
                            elite.fitness_expensive = new_fitness;
                            elite.fitness_cheap = new_fitness;
                        } else {
                            // Reject LS changes - keep original elite unchanged
                            elite = population[i];
                        }
                    }
                }
                
                new_pop.push_back(elite);
            }
            
            // // Generate offspring - evaluate ALL with expensive decoder
            // // Dynamic mutation: increase near end to escape local optima
            double dynamic_mutation = mutation_rate;
            if (gen > generations * 0.7) {
                dynamic_mutation = min(0.5, mutation_rate * 1.5);  // Boost in final 30%
            }
            
            while (new_pop.size() < population_size) {
                auto parent1 = tournament_selection(population);
                auto parent2 = tournament_selection(population);
                
                auto child = crossover(parent1, parent2);
                
                // Apply dynamic mutation
                uniform_real_distribution<double> real_dist(0.0, 1.0);
                if (real_dist(rng) < dynamic_mutation) {
                    child = mutate(child);
                }

                // Evaluate with EXPENSIVE decoder for consistency
                auto placements = decode_solution_expensive(child);
                double fitness = calculate_fitness(placements);
                
                new_pop.push_back({child, fitness, fitness});  // both fitnesses same
            }
            
            // ADAPTIVE POPULATION REFRESH (Enhancement #2)
            // GCS-inspired: abandon worst nests, build new ones when stuck
            // Only trigger every 10 gens AND when stagnant (no improve for 5+ gens)
            if (gens_no_improve >= 6 && gens_no_improve % 6 == 0) {
                int refresh_count = (int)(population_size * 0.50);  // Replace bottom 20%
                log << "  [POPULATION REFRESH] Replacing worst " << refresh_count 
                    << " individuals with heuristic solutions" << endl;
                
                // Cycle through different heuristics based on generation
                int heuristic_idx = (gen / 10) % 7;  // 7 heuristics available
                const auto& chosen_order = heuristic_orders[heuristic_idx];
                
                // Replace worst individuals (already sorted, so bottom of population)
                for (int i = 0; i < refresh_count && i < population_size; ++i) {
                    int replace_idx = population_size - 1 - i;  // From bottom
                    
                    // Create heuristic individual with randomized rotations
                    vector<Gene> fresh_indiv;
                    fresh_indiv.reserve(chosen_order.size());
                    for (int item_idx : chosen_order) {
                        int shape_id = item_to_type_id[item_idx];
                        const auto &poly_type = poly_type_map[shape_id];
                        int rot = 0;
                        if (!poly_type.allowed_orientations.empty()) {
                            uniform_int_distribution<int> dist(0, (int)poly_type.allowed_orientations.size() - 1);
                            rot = poly_type.allowed_orientations[dist(rng)];
                        }
                        fresh_indiv.push_back({item_idx, rot});
                    }
                    
                    // Evaluate and replace
                    auto fresh_places = decode_solution_expensive(fresh_indiv);
                    double fresh_fitness = calculate_fitness(fresh_places);
                    new_pop[replace_idx] = {fresh_indiv, fresh_fitness, fresh_fitness};
                }
            }
            
            population = new_pop;
            
            // SINGLE UPDATE POINT: Check global best at end of generation
            // After all operations (sorting, elite LS, offspring generation, refresh)
            sort(population.begin(), population.end(), 
                 [](const Individual& a, const Individual& b) { 
                     return a.fitness_expensive > b.fitness_expensive; 
                 });
            
            if (population[0].fitness_expensive > global_best_fitness + 1e-6) {
                global_best_fitness = population[0].fitness_expensive;
                global_best_individual = population[0].genes;
                gens_no_improve = 0;

                // VERIFY: The genes we just saved should match the fitness
                auto verify_places = decode_solution_expensive(global_best_individual);
                double verify_width = calculate_width(verify_places);

                log << "verify_width: " << verify_width << ", expected_width: " << -global_best_fitness << endl;
                // double expected_width = -global_best_fitness;
                // if (abs(verify_width - expected_width) > 1e-3) {
                //     log << "  [ERROR] Global best genes mismatch! Expected: " << expected_width 
                //         << ", Got: " << verify_width << endl;
                // }
            } else {
                gens_no_improve++;
            }
            
            double best_width = -global_best_fitness;  // fitness = -width
            log << "Generation " << (gen + 1) << "/" << generations 
                << " - Best Width: " << best_width;
            if (gens_no_improve > 0) {
                log << " (no improve: " << gens_no_improve << ")";
            }
            log << endl;
            
            // EARLY STOPPING: If stuck for too long, terminate
            // For small instances (<30 items): stop after 50 gens no improvement
            // For larger instances: stop after 100 gens no improvement
            int early_stop_threshold = (n_items < 30) ? 50 : 100;
            if (gens_no_improve >= early_stop_threshold) {
                log << "  [EARLY STOP] No improvement for " << gens_no_improve 
                    << " generations - terminating early" << endl;
                break;
            }
        }
        
        // Final intensive local search on best solution
        log << "Applying final local search to best solution..." << endl;
        
        // Get baseline width before local search
        auto baseline_places = decode_solution_expensive(global_best_individual);
        double baseline_width = calculate_width(baseline_places);
        log << "  Width before final LS: " << baseline_width << endl;
        
        Individual best_individual;
        best_individual.genes = global_best_individual;
        
        // Multi-pass rotation optimization on final solution
        bool improved = true;
        int ls_passes = 0;
        while (improved && ls_passes < 3) {
            improved = false;
            ls_passes++;
            
            auto current_places = decode_solution_expensive(best_individual.genes);
            double current_width = calculate_width(current_places);
            
            for (int idx = 0; idx < (int)best_individual.genes.size(); ++idx) {
                int item_id = best_individual.genes[idx].item_id;
                int shape_id = item_to_type_id[item_id];
                const auto &poly_type = poly_type_map[shape_id];
                if (poly_type.allowed_orientations.size() <= 1) continue;

                int original_rot = best_individual.genes[idx].rotation;
                bool found_better = false;
                
                for (int angle_idx : poly_type.allowed_orientations) {
                    if (angle_idx == original_rot) continue;
                    best_individual.genes[idx].rotation = angle_idx;
                    auto trial_places = decode_solution_expensive(best_individual.genes);
                    double trial_width = calculate_width(trial_places);
                    if (trial_width < current_width - 1e-6) {
                        current_width = trial_width;
                        current_places = trial_places;
                        improved = true;
                        found_better = true;
                        break;  // First improvement
                    }
                }
                
                if (!found_better) {
                    best_individual.genes[idx].rotation = original_rot;  // Restore if no improvement
                }
                
                if (improved) {
                    break;  // Restart from beginning
                }
            }
            
            if (improved) {
                log << "  Final LS pass " << ls_passes << ": improved to width " << current_width << endl;
            }
        }
        
        // Safety check: only accept LS result if it's actually better
        auto final_places = decode_solution_expensive(best_individual.genes);
        double final_width = calculate_width(final_places);
        
        if (final_width < baseline_width - 1e-6) {
            // Accept improvement
            global_best_individual = best_individual.genes;
            log << "Final best width after GA + final local search: " << final_width << " (improved)" << endl;
        } else {
            // Reject - keep original
            final_places = baseline_places;
            final_width = baseline_width;
            log << "Final LS did not improve - keeping GA best: " << baseline_width << endl;
        }
        
        auto best_places = final_places;
        double best_width = final_width;

        // Write to file using the best found placements
        write_solution(best_places, output_file, log);
        
        return best_places;
    }
    
    // Public method to calculate width from placements
    double get_width(const vector<Placement>& placements) {
        return calculate_width(placements);
    }

private:
    // Filter orientations that fit within sheet height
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
    
    // Tabu-style improvement starting from a single individual
    vector<Gene> tabu_improve(const vector<Gene>& start, ostream& log) {
        vector<Gene> best = start;
        auto best_places = decode_solution(best);
        double best_width = calculate_width(best_places);

        vector<Gene> current = best;
        auto current_places = best_places;
        double current_width = best_width;

        const int max_iters = 200;          // total tabu iterations
        const int max_no_improve = 40;      // stop if no improvement for many iterations
        const int candidate_tries = 60;     // candidates per iteration

        struct Move { int i, j; bool is_block; };
        const int tabu_tenure = 15;
        deque<Move> tabu_list;

        auto is_tabu = [&](int i, int j, bool is_block) {
            for (const auto &m : tabu_list) {
                if (m.is_block == is_block && m.i == i && m.j == j) return true;
                if (m.is_block == is_block && m.i == j && m.j == i) return true;
            }
            return false;
        };

        int no_improve = 0;
        int n = (int)current.size();

        for (int iter = 0; iter < max_iters && no_improve < max_no_improve; ++iter) {
            double best_neighbor_width = numeric_limits<double>::infinity();
            vector<Gene> best_neighbor;
            Move best_move{0,0,false};

            // Sample a set of random neighbor moves
            for (int t = 0; t < candidate_tries; ++t) {
                if (n < 2) break;
                uniform_real_distribution<double> real_dist(0.0, 1.0);
                double r = real_dist(rng);

                bool use_block = (r < 0.5 && n > 4);
                int i = rng() % n;
                int j = rng() % n;
                if (i == j) continue;
                if (i > j) swap(i, j);

                vector<Gene> cand = current;

                if (use_block) {
                    // block move [i,j] to a random new position
                    vector<Gene> block(cand.begin() + i, cand.begin() + j + 1);
                    cand.erase(cand.begin() + i, cand.begin() + j + 1);
                    int new_pos = rng() % (int)(cand.size() + 1);
                    cand.insert(cand.begin() + new_pos, block.begin(), block.end());
                } else {
                    // simple swap
                    swap(cand[i], cand[j]);
                }

                double cand_width = calculate_width(decode_solution(cand));

                bool tabu = is_tabu(i, j, use_block);
                bool aspiration = (cand_width + 1e-6 < best_width);
                if (tabu && !aspiration) continue;

                if (cand_width + 1e-6 < best_neighbor_width) {
                    best_neighbor_width = cand_width;
                    best_neighbor.swap(cand);
                    best_move = {i, j, use_block};
                }
            }

            if (best_neighbor.empty()) {
                no_improve++;
                continue;
            }

            // move to best neighbor
            current.swap(best_neighbor);
            current_places = decode_solution(current);
            current_width = best_neighbor_width;

            // update tabu list
            tabu_list.push_back(best_move);
            if ((int)tabu_list.size() > tabu_tenure) {
                tabu_list.pop_front();
            }

            // update global best
            if (current_width + 1e-6 < best_width) {
                best_width = current_width;
                best = current;
                best_places = current_places;
                no_improve = 0;
                log << "  [tabu] improved width to " << best_width << " at iter " << iter << endl;
            } else {
                no_improve++;
            }
        }

        return best;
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
    
    vector<Gene> init_individual() {
        vector<int> perm(n_items);
        for (int i = 0; i < n_items; i++) perm[i] = i;
        shuffle(perm.begin(), perm.end(), rng);

        vector<Gene> individual;
        individual.reserve(n_items);
        for (int item_idx : perm) {
            int shape_id = item_to_type_id[item_idx];
            const auto &poly_type = poly_type_map[shape_id];
            int rot = 0;
            if (!poly_type.allowed_orientations.empty()) {
                uniform_int_distribution<int> dist(0, (int)poly_type.allowed_orientations.size() - 1);
                rot = poly_type.allowed_orientations[dist(rng)];
            }
            Gene g{item_idx, rot};
            individual.push_back(g);
        }
        return individual;
    }

    // EXPENSIVE DECODER: All 4 sources (NFP vertices + IFR + intersections)
    // Used only for elite individuals during local search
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

            // Collect candidate positions from NFPs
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
                    
                    // Check boundaries: left boundary and height constraint
                    if (cand_x + current_bbox.x_min >= 0 &&
                        cand_y + current_bbox.y_min >= 0 &&
                        cand_y + current_bbox.y_max <= sheet_height) {
                        candidate_positions.push_back(Point(cand_x, cand_y));
                    }
                }
            }

            // SOURCE 2: IFR (Inner-Fit Rectangle) vertices - container boundary positions
            // Try placing item touching left wall (x = 0)
            {
                double left_x = -current_bbox.x_min;  // x position to make left edge at 0
                // Try various y positions along left wall
                candidate_positions.push_back(Point(left_x, -current_bbox.y_min)); // bottom-left corner
                
                // Also try y positions from existing NFP vertices (items sliding along left wall)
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
            
            // Try placing item touching bottom (y = 0)
            {
                double bottom_y = -current_bbox.y_min;  // y position to make bottom edge at 0
                // Try various x positions along bottom wall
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
            
            // SOURCE 3: Intersections between NFP edges
            // EXPENSIVE: Only compute for later items when layout is more constrained
            // Skip for first ~40% of items (when there's still plenty of space)
            if (placements.size() < n_items) {  // Only for constrained items
                vector<const NFPPolygon*> nfp_polys;
                vector<Point> nfp_offsets;
                
                // Collect all NFPs relative to current item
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
                        
                        // Check each edge of nfp1 against each edge of nfp2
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
                                    // Found intersection point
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
            
            // SOURCE 4: Intersections between IFR edges and NFP edges
            // IFR boundaries: left wall (x=0), bottom (y=0), top (y=sheet_height)
            for (const auto& pl : placements) {
                int placed_shape_id = item_to_type_id[pl.item_id];
                auto nfp_key = make_tuple(placed_shape_id, pl.rotation, current_shape_id, current_rot);
                auto it = nfp_library.find(nfp_key);
                if (it == nfp_library.end()) continue;
                
                const NFPPolygon& nfp = it->second;
                
                // Check intersections with left wall (x = 0)
                double left_x = -current_bbox.x_min;
                for (size_t e = 0; e < nfp.vertices.size(); ++e) {
                    size_t e_next = (e + 1) % nfp.vertices.size();
                    double x1 = pl.x + nfp.vertices[e].x;
                    double y1 = pl.y + nfp.vertices[e].y;
                    double x2 = pl.x + nfp.vertices[e_next].x;
                    double y2 = pl.y + nfp.vertices[e_next].y;
                    
                    // Intersection with vertical line x = left_x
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
                
                // Check intersections with bottom (y = 0)
                double bottom_y = -current_bbox.y_min;
                for (size_t e = 0; e < nfp.vertices.size(); ++e) {
                    size_t e_next = (e + 1) % nfp.vertices.size();
                    double x1 = pl.x + nfp.vertices[e].x;
                    double y1 = pl.y + nfp.vertices[e].y;
                    double x2 = pl.x + nfp.vertices[e_next].x;
                    double y2 = pl.y + nfp.vertices[e_next].y;
                    
                    // Intersection with horizontal line y = bottom_y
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
            
            // Remove duplicate candidates (within epsilon)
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

            // Filter candidates: remove positions inside any NFP interior
            // According to paper Eq. (10): (x,y) ∉ int(NFP(Pi,Pk))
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

            // Sort by leftmost-lowest criterion (X-first for width minimization)
            sort(valid_candidates.begin(), valid_candidates.end(), 
                 [](const Point& a, const Point& b) {
                     if (abs(a.x - b.x) > 1e-9) return a.x < b.x;
                     return a.y < b.y;
                 });

            // Pick the leftmost-lowest valid position
            // (already filtered for NFP interior, so guaranteed valid)
            double best_x = 999999.0, best_y = 0.0;
            if (!valid_candidates.empty()) {
                best_x = valid_candidates[0].x;
                best_y = valid_candidates[0].y;
            }

            placements.push_back({best_x, best_y, current_id, current_rot});
        }

        return placements;
    }

    // Default decoder wrapper - calls cheap decoder (for GA evolution)
    vector<Placement> decode_solution(const vector<Gene>& individual) {
        return decode_solution_cheap(individual);
    }

    // Fitness and GA operators
    double calculate_fitness(const vector<Placement>& placements) {
        double w = calculate_width(placements);
        return -w;
    }

    double calculate_width(const vector<Placement>& placements) {
        if (placements.empty()) return 1e12; // very bad

        double max_x = -numeric_limits<double>::infinity();
        for (const auto& p : placements) {
            // Sentinel check: infeasible layout
            if (p.x > 9e8) {
                return 1e12; // extremely bad width
            }
            int shape_id = item_to_type_id[p.item_id];
            const BBox& bbox = bounding_boxes[{shape_id, p.rotation}];
            max_x = max(max_x, p.x + bbox.x_max);
        }
        return max_x;
    }

    // Helper: Generate Lévy flight step size using Mantegna algorithm
    double generate_levy_step(double lambda = 1.5) {
        // Mantegna algorithm for symmetric Lévy stable distribution
        const double pi = 3.14159265358979323846;
        
        // Calculate sigma_u
        double num = tgamma(1.0 + lambda) * sin(pi * lambda / 2.0);
        double den = tgamma((1.0 + lambda) / 2.0) * lambda * pow(2.0, (lambda - 1.0) / 2.0);
        double sigma_u = pow(num / den, 1.0 / lambda);
        
        // Generate u and v from normal distributions
        normal_distribution<double> norm_u(0.0, sigma_u * sigma_u);
        normal_distribution<double> norm_v(0.0, 1.0);
        
        double u = norm_u(rng);
        double v = norm_v(rng);
        
        // Calculate step size
        double step = u / pow(abs(v), 1.0 / lambda);
        
        return step;
    }

    vector<Gene> mutate(vector<Gene>& individual) {
        uniform_real_distribution<double> real_dist(0.0, 1.0);
        int n = individual.size();

        double r = real_dist(rng);
        if (r < 0.33) {
            // Swap mutation
            uniform_int_distribution<int> dist(0, n - 1);
            int i = dist(rng), j = dist(rng);
            swap(individual[i], individual[j]);
        } else if (r < 0.67) {
            // Rotation mutation
            uniform_int_distribution<int> dist(0, n - 1);
            int i = dist(rng);
            int shape_id = item_to_type_id[individual[i].item_id];
            const auto &poly_type = poly_type_map[shape_id];
            if (!poly_type.allowed_orientations.empty()) {
                uniform_int_distribution<int> rot_dist(0, (int)poly_type.allowed_orientations.size() - 1);
                int new_rot = poly_type.allowed_orientations[rot_dist(rng)];
                individual[i].rotation = new_rot;
            }
        } else {
            // Lévy flight mutation (GCS-inspired long jumps)
            // Generate step size with heavy-tailed distribution
            double levy_step = generate_levy_step(1.5);
            
            // Clamp step size to reasonable range [1, n/2]
            int step_size = (int)abs(levy_step);
            step_size = max(1, min(step_size, n / 2));
            
            // Move a block of 'step_size' items to random position
            uniform_int_distribution<int> start_dist(0, n - step_size);
            int start_pos = start_dist(rng);
            
            vector<Gene> block(individual.begin() + start_pos, 
                             individual.begin() + start_pos + step_size);
            individual.erase(individual.begin() + start_pos, 
                           individual.begin() + start_pos + step_size);
            
            uniform_int_distribution<int> new_pos_dist(0, (int)individual.size());
            int new_pos = new_pos_dist(rng);
            individual.insert(individual.begin() + new_pos, block.begin(), block.end());
        }

        return individual;
    }
    

    void write_solution(const vector<Placement>& placements, const string& filename, ostream& log = cout) {
        ofstream out(filename);
        out << placements.size() << "\n";
        for (const auto& p : placements) {
            out << p.x << " " << p.y << " " << p.item_id << " " << p.rotation << "\n";
        }
        out.close();
        log << "Solution written to " << filename << endl;
    }
    
    // // Helper: local improvement on a single individual after GA
    // // Uses EXPENSIVE decoder for best quality
    // vector<Gene> final_local_search(const vector<Gene>& base_individual) {
    //     vector<Gene> current = base_individual;
    //     auto current_places = decode_solution_expensive(current);  // EXPENSIVE decoder
    //     double current_width = calculate_width(current_places);

    //     bool improved = true;
    //     int iter = 0;
    //     const int max_iters = 50;

    //     while (improved && iter < max_iters) {
    //         improved = false;
    //         iter++;

    //         // 1) rotation tweaks
    //         for (int idx = 0; idx < (int)current.size(); ++idx) {
    //             int item_id = current[idx].item_id;
    //             int shape_id = item_to_type_id[item_id];
    //             const auto &poly_type = poly_type_map[shape_id];
    //             if (poly_type.allowed_orientations.size() <= 1) continue;

    //             int original_rot = current[idx].rotation;
    //             for (int angle_idx : poly_type.allowed_orientations) {
    //                 if (angle_idx == original_rot) continue;
    //                 current[idx].rotation = angle_idx;
    //                 auto trial_places = decode_solution_expensive(current);  // EXPENSIVE decoder
    //                 double trial_width = calculate_width(trial_places);
    //                 if (trial_width < current_width - 1e-6) {
    //                     current_width = trial_width;
    //                     current_places.swap(trial_places);
    //                     original_rot = angle_idx;
    //                     improved = true;
    //                     break;
    //                 }
    //             }
    //             current[idx].rotation = original_rot;
    //         }

    //         if (improved) continue;

    //         // 3) small window rebuild on tail
    //         int K = min(8, n);
    //         int start = max(0, n - K);
    //         vector<int> idxs;
    //         for (int i = start; i < n; ++i) idxs.push_back(i);

    //         for (int attempt = 0; attempt < 5 && !improved; ++attempt) {
    //             vector<Gene> candidate = current;
    //             // extract tail genes
    //             vector<Gene> tail;
    //             for (int i = start; i < n; ++i) tail.push_back(candidate[i]);
    //             // random shuffle tail
    //             shuffle(tail.begin(), tail.end(), rng);
    //             // put back
    //             for (int i = 0; i < (int)tail.size(); ++i) {
    //                 candidate[start + i] = tail[i];
    //             }

    //             auto trial_places = decode_solution_expensive(candidate);  // EXPENSIVE decoder
    //             double trial_width = calculate_width(trial_places);
    //             if (trial_width < current_width - 1e-6) {
    //                 current.swap(candidate);
    //                 current_width = trial_width;
    //                 current_places.swap(trial_places);
    //                 improved = true;
    //                 break;
    //             }
    //         }
    //     }

    //     return current;
    // }
};

#endif  // GA_WITH_REAL_LAYER_CPP

// or compile this as a library

