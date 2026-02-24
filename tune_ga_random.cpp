// Hyperparameter Tuning for GA (Grid Search + Randomized Search)
// Keeps population_size and generations constant per dataset size
// Tunes: mutation_rate, crossover_rate, elitism

#include "ga_solver.cpp"
#include <chrono>
#include <iomanip>
#include <numeric>
#include <random>

struct TuningResult {
    int pop_size;
    int generations;
    double mutation_rate;
    double crossover_rate;
    int elitism;
    double avg_width;
    double best_width;
    double worst_width;
    double std_dev;
    double avg_time;
    int total_evaluations;  // pop_size * generations for fair comparison
};

// Grid search with fixed pop/gen per dataset size
vector<TuningResult> grid_search_ga(
    const string& dataset_name,
    const vector<PolygonType>& polygons,
    const map<int, int>& quantities,
    double sheet_height,
    const json& nfp_library,
    int n_items,
    int num_trials = 2
) {
    vector<TuningResult> results;
    
    // Determine fixed pop_size and generations based on dataset size
    int pop_size, generations;
    if (n_items < 33) {
        pop_size = 200;
        generations = 50;
    } else if (n_items < 66) {
        pop_size = 50;
        generations = 30;
    } else {
        pop_size = 80;
        generations = 30;
    }
    
    cout << "\n========================================" << endl;
    cout << "Grid Search for: " << dataset_name << endl;
    cout << "Items: " << n_items << endl;
    cout << "FIXED: pop_size=" << pop_size << ", generations=" << generations << endl;
    cout << "========================================\n" << endl;
    
    // Define parameter grid for tuning
    vector<double> mutation_rates = {0.1, 0.2, 0.3, 0.4, 0.5};
    vector<double> crossover_rates = {0.6, 0.7, 0.8, 0.9};
    vector<int> elitism_counts = {2, 3, 5, 7};
    
    int total_configs = mutation_rates.size() * crossover_rates.size() * elitism_counts.size();
    
    cout << "Grid size: " << mutation_rates.size() << " × " 
         << crossover_rates.size() << " × " 
         << elitism_counts.size() << " = " 
         << total_configs << " configurations" << endl;
    cout << "Trials per config: " << num_trials << endl;
    cout << "Total runs: " << (total_configs * num_trials) << "\n" << endl;
    
    int config_num = 0;
    
    for (double mut : mutation_rates) {
        for (double cross : crossover_rates) {
            for (int elit : elitism_counts) {
                config_num++;
                
                cout << "Config " << config_num << "/" << total_configs 
                     << ": mut=" << fixed << setprecision(2) << mut 
                     << ", cross=" << cross 
                     << ", elit=" << elit << flush;
                
                // Run multiple trials
                vector<double> widths;
                vector<double> times;
                
                for (int trial = 0; trial < num_trials; trial++) {
                    auto start_time = chrono::high_resolution_clock::now();
                    
                    // Create GA with current parameters
                    GeneticAlgorithmSolver2 ga(
                        polygons, quantities, sheet_height,
                        pop_size, mut, cross, generations, elit,
                        42 + config_num * 100 + trial  // Unique seed
                    );
                    
                    // Load NFP library into GA
                    stringstream nfp_log;
                    ga.load_nfp_library(nfp_library, nfp_log);  // Silent load
                    
                    // Run GA
                    string temp_output = "temp_tune_" + dataset_name + "_" + 
                                        to_string(config_num) + "_" + 
                                        to_string(trial) + ".txt";
                    stringstream dummy_log;  // Silent execution
                    auto placements = ga.solve(temp_output, dummy_log);
                    double width = ga.get_width(placements);
                    
                    auto end_time = chrono::high_resolution_clock::now();
                    double elapsed = chrono::duration<double>(end_time - start_time).count();
                    
                    widths.push_back(width);
                    times.push_back(elapsed);
                    
                    // Clean up temp file
                    remove(temp_output.c_str());
                }
                
                // Compute statistics
                double avg_width = accumulate(widths.begin(), widths.end(), 0.0) / widths.size();
                double best_width = *min_element(widths.begin(), widths.end());
                double worst_width = *max_element(widths.begin(), widths.end());
                double avg_time = accumulate(times.begin(), times.end(), 0.0) / times.size();
                
                // Compute standard deviation
                double sq_sum = 0.0;
                for (double w : widths) {
                    sq_sum += (w - avg_width) * (w - avg_width);
                }
                double std_dev = sqrt(sq_sum / widths.size());
                
                results.push_back({
                    pop_size, generations,
                    mut, cross, elit,
                    avg_width, best_width, worst_width, std_dev, avg_time,
                    pop_size * generations  // total evaluations
                });
                
                cout << " → Avg: " << fixed << setprecision(2) << avg_width 
                     << ", Best: " << best_width 
                     << ", StdDev: " << std_dev
                     << ", Time: " << avg_time << "s" << endl;
            }
        }
    }
    
    // Sort by average width (best first)
    sort(results.begin(), results.end(), 
         [](const TuningResult& a, const TuningResult& b) {
             return a.avg_width < b.avg_width;
         });
    
    // Write results to CSV
    string csv_filename = "tuning_grid_" + dataset_name + ".csv";
    ofstream csv(csv_filename);
    csv << "pop_size,generations,total_evals,mutation_rate,crossover_rate,elitism,"
        << "avg_width,best_width,worst_width,std_dev,avg_time_sec\n";
    for (const auto& r : results) {
        csv << r.pop_size << ","
            << r.generations << ","
            << r.total_evaluations << ","
            << fixed << setprecision(4) << r.mutation_rate << ","
            << r.crossover_rate << ","
            << r.elitism << ","
            << setprecision(2) << r.avg_width << ","
            << r.best_width << ","
            << r.worst_width << ","
            << r.std_dev << ","
            << setprecision(1) << r.avg_time << "\n";
    }
    csv.close();
    
    cout << "\nResults saved to: " << csv_filename << endl;
    
    return results;
}

// Randomized Search CV (much faster than grid search)
// Now includes (pop_size, generations) pairs tuning
vector<TuningResult> randomized_search_ga(
    const string& dataset_name,
    const vector<PolygonType>& polygons,
    const map<int, int>& quantities,
    double sheet_height,
    const json& nfp_library,
    int n_items,
    int n_iter = 20,  // Number of random configurations to try
    int num_trials = 3  // Trials per configuration
) {
    vector<TuningResult> results;
    
    // Define (pop_size, generations) pairs with similar computational budget
    // Budget = pop_size * generations (roughly equal evaluations)
    vector<pair<int, int>> pop_gen_pairs;
    
    if (n_items < 33) {
        // albano
        // Small instances: budget ~1500-6000 evaluations
        pop_gen_pairs = {
            {50, 100},
            {80, 60},
            {100, 50},
            {125, 40},
            {150, 30},
            {200, 25}
        };
    } else if (n_items < 66) {
        // swim
        // Medium instances: budget ~900-3000 evaluations
        pop_gen_pairs = {
            {20, 50},
            {30, 30},
            {40, 25},
        };
    } else {
        // shirts
        // Large instances: budget ~900-3000 evaluations
        pop_gen_pairs = {
            {20, 50},
            {30, 30},
            {40, 25},
        };
    }
    
    cout << "\n========================================" << endl;
    cout << "Randomized Search for: " << dataset_name << endl;
    cout << "Items: " << n_items << endl;
    cout << "Tuning: pop_size, generations, mutation_rate, crossover_rate, elitism" << endl;
    cout << "========================================\n" << endl;
    
    // Define parameter distributions
    vector<double> mut_rates = {0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5};
    vector<double> cross_rates = {0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95};
    vector<int> elitism_counts = {2, 3, 4, 5};
    uniform_int_distribution<int> pop_gen_idx(0, pop_gen_pairs.size() - 1);  // Random pair
    
    random_device rd;
    mt19937 gen(rd());
    
    cout << "Random configurations: " << n_iter << endl;
    cout << "Trials per config: " << num_trials << endl;
    cout << "Total runs: " << (n_iter * num_trials) << "\n" << endl;
    
    for (int config_num = 1; config_num <= n_iter; config_num++) {
        // Sample random (pop_size, generations) pair
        auto [pop_size, generations] = pop_gen_pairs[pop_gen_idx(gen)];
        int total_evals = pop_size * generations;
        
        // Sample random parameters
        double mut = round(mut_rates[uniform_int_distribution<int>(0, mut_rates.size() - 1)(gen)] * 100) / 100.0;      // Round to 2 decimals
        double cross = round(cross_rates[uniform_int_distribution<int>(0, cross_rates.size() - 1)(gen)] * 100) / 100.0;
        int elit = elitism_counts[uniform_int_distribution<int>(0, elitism_counts.size() - 1)(gen)];
        
        cout << "Config " << config_num << "/" << n_iter 
             << ": pop=" << pop_size << ", gen=" << generations 
             << " (evals=" << total_evals << ")"
             << ", mut=" << fixed << setprecision(2) << mut 
             << ", cross=" << cross 
             << ", elit=" << elit << flush;
        
        // Run multiple trials
        vector<double> widths;
        vector<double> times;
        
        for (int trial = 0; trial < num_trials; trial++) {
            auto start_time = chrono::high_resolution_clock::now();
            
            // Create GA with current parameters
            GeneticAlgorithmSolver2 ga(
                polygons, quantities, sheet_height,
                pop_size, mut, cross, generations, elit,
                42 + config_num * 100 + trial  // Unique seed
            );
            
            // Load NFP library into GA
            stringstream nfp_log;
            ga.load_nfp_library(nfp_library, nfp_log);  // Silent load
            
            // Run GA
            string temp_output = "temp_tune_" + dataset_name + "_" + 
                                to_string(config_num) + "_" + 
                                to_string(trial) + ".txt";
            stringstream dummy_log;  // Silent execution
            auto placements = ga.solve(temp_output, dummy_log);
            double width = ga.get_width(placements);
            
            auto end_time = chrono::high_resolution_clock::now();
            double elapsed = chrono::duration<double>(end_time - start_time).count();
            
            widths.push_back(width);
            times.push_back(elapsed);
            
            // Clean up temp file
            remove(temp_output.c_str());
        }
        
        // Compute statistics
        double avg_width = accumulate(widths.begin(), widths.end(), 0.0) / widths.size();
        double best_width = *min_element(widths.begin(), widths.end());
        double worst_width = *max_element(widths.begin(), widths.end());
        double avg_time = accumulate(times.begin(), times.end(), 0.0) / times.size();
        
        // Compute standard deviation
        double sq_sum = 0.0;
        for (double w : widths) {
            sq_sum += (w - avg_width) * (w - avg_width);
        }
        double std_dev = sqrt(sq_sum / widths.size());
        
        results.push_back({
            pop_size, generations,
            mut, cross, elit,
            avg_width, best_width, worst_width, std_dev, avg_time,
            pop_size * generations  // total evaluations
        });
        
        cout << " → Avg: " << fixed << setprecision(2) << avg_width 
             << ", Best: " << best_width 
             << ", StdDev: " << std_dev
             << ", Time: " << avg_time << "s" << endl;
    }
    
    // Sort by average width (best first)
    sort(results.begin(), results.end(), 
         [](const TuningResult& a, const TuningResult& b) {
             return a.avg_width < b.avg_width;
         });
    
    // Write results to CSV
    string csv_filename = "tuning_random_" + dataset_name + ".csv";
    ofstream csv(csv_filename);
    csv << "pop_size,generations,total_evals,mutation_rate,crossover_rate,elitism,"
        << "avg_width,best_width,worst_width,std_dev,avg_time_sec\n";
    for (const auto& r : results) {
        csv << r.pop_size << ","
            << r.generations << ","
            << r.total_evaluations << ","
            << fixed << setprecision(4) << r.mutation_rate << ","
            << r.crossover_rate << ","
            << r.elitism << ","
            << setprecision(2) << r.avg_width << ","
            << r.best_width << ","
            << r.worst_width << ","
            << r.std_dev << ","
            << setprecision(1) << r.avg_time << "\n";
    }
    csv.close();
    
    cout << "\nResults saved to: " << csv_filename << endl;
    
    return results;
}

void print_top_results(const vector<TuningResult>& results, int top_n = 5) {
    cout << "\n========================================" << endl;
    cout << "TOP " << top_n << " CONFIGURATIONS" << endl;
    cout << "========================================" << endl;
    
    for (int i = 0; i < min(top_n, (int)results.size()); i++) {
        const auto& r = results[i];
        cout << "\nRank " << (i + 1) << ":" << endl;
        cout << "  Parameters:" << endl;
        cout << "    Population: " << r.pop_size << endl;
        cout << "    Generations: " << r.generations << endl;
        cout << "    Total Evaluations: " << r.total_evaluations << endl;
        cout << "    Mutation Rate: " << fixed << setprecision(3) << r.mutation_rate << endl;
        cout << "    Crossover Rate: " << r.crossover_rate << endl;
        cout << "    Elitism: " << r.elitism << endl;
        cout << "  Results:" << endl;
        cout << "    Avg Width: " << setprecision(2) << r.avg_width 
             << " (±" << r.std_dev << ")" << endl;
        cout << "    Best Width: " << r.best_width << endl;
        cout << "    Worst Width: " << r.worst_width << endl;
        cout << "    Avg Time: " << setprecision(1) << r.avg_time << "s" << endl;
    }
    cout << "\n========================================\n" << endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        cout << "Usage: " << argv[0] << " <dataset_name> [search_type] [n_iter]" << endl;
        cout << "  search_type: 'grid' or 'random' (default: random)" << endl;
        cout << "  n_iter: number of random configs (default: 20, only for random search)" << endl;
        cout << "Example: " << argv[0] << " swim random 30" << endl;
        return 1;
    }
    
    string dataset_name = argv[1];
    string search_type = (argc >= 3) ? argv[2] : "random";
    int n_iter = (argc >= 4) ? atoi(argv[3]) : 20;
    
    cout << "Loading dataset: " << dataset_name << endl;
    
    // Load polygon data
    string poly_file = "cleaned/" + dataset_name + "_parsed.json";
    ifstream poly_stream(poly_file);
    if (!poly_stream.is_open()) {
        cerr << "Error: Could not open " << poly_file << endl;
        return 1;
    }
    json poly_json;
    poly_stream >> poly_json;
    poly_stream.close();
    
    // Parse polygons and quantities (same format as batch_solver.cpp)
    vector<PolygonType> polygon_types;
    map<int, int> quantities;
    double sheet_height = poly_json["board"]["height"].get<double>();
    
    for (const auto& piece : poly_json["pieces"]) {
        PolygonType pt;
        pt.shape_id = piece["id"];
        
        for (const auto& angle : piece["allowed_orientations"]) {
            pt.allowed_orientations.push_back((int)(angle.get<double>() / 90.0));
        }
        
        for (const auto& v : piece["vertices"]) {
            pt.vertices.push_back(Point(v[0], v[1]));
        }
        
        polygon_types.push_back(pt);
        quantities[pt.shape_id] = piece["quantity"];
    }
    
    // Calculate total items
    int n_items = 0;
    for (const auto& [shape_id, qty] : quantities) {
        n_items += qty;
    }
    
    cout << "Dataset loaded:" << endl;
    cout << "  Items: " << n_items << endl;
    cout << "  Unique shapes: " << polygon_types.size() << endl;
    cout << "  Sheet height: " << sheet_height << endl;
    
    // Extract NFP library from parsed JSON (it's embedded in the file)
    if (!poly_json.contains("nfps")) {
        cerr << "Error: NFP library not found in " << poly_file << endl;
        return 1;
    }
    json nfp_json = poly_json["nfps"];
    cout << "NFP library extracted from parsed data\n" << endl;
    
    // Run search based on type
    vector<TuningResult> results;
    
    if (search_type == "grid") {
        cout << "Running GRID SEARCH (exhaustive, slow)..." << endl;
        results = grid_search_ga(
            dataset_name,
            polygon_types,
            quantities,
            sheet_height,
            nfp_json,
            n_items,
            2  // 2 trials per configuration
        );
    } else {
        cout << "Running RANDOMIZED SEARCH (faster, efficient)..." << endl;
        results = randomized_search_ga(
            dataset_name,
            polygon_types,
            quantities,
            sheet_height,
            nfp_json,
            n_items,
            n_iter,  // Number of random configurations
            2  // 3 trials per configuration
        );
    }
    
    // Print top results
    print_top_results(results, 10);
    
    // Save summary
    string summary_file = "tuning_summary_" + dataset_name + "_" + to_string(time(nullptr)) + ".txt";
    ofstream summary(summary_file);
    summary << (search_type == "grid" ? "Grid" : "Randomized") 
            << " Search Results for: " << dataset_name << endl;
    summary << "======================================\n" << endl;
    summary << "Dataset Info:" << endl;
    summary << "  Items: " << n_items << endl;
    summary << "  Fixed Parameters:" << endl;
    
    if (n_items < 33) {
        summary << "    Population: 300\n";
        summary << "    Generations: 100\n";
    } else if (n_items < 66) {
        summary << "    Population: 50\n";
        summary << "    Generations: 30\n";
    } else {
        summary << "    Population: 80\n";
        summary << "    Generations: 30\n";
    }
    
    summary << "\nTop 10 Configurations:\n" << endl;
    for (int i = 0; i < min(10, (int)results.size()); i++) {
        const auto& r = results[i];
        summary << "Rank " << (i + 1) << ": "
                << "pop=" << r.pop_size << ", gen=" << r.generations 
                << " (evals=" << r.total_evaluations << ")"
                << ", mut=" << fixed << setprecision(2) << r.mutation_rate
                << ", cross=" << r.crossover_rate
                << ", elit=" << r.elitism
                << " → Avg=" << r.avg_width
                << " (±" << r.std_dev << ")"
                << ", Best=" << r.best_width
                << ", Time=" << setprecision(1) << r.avg_time << "s"
                << endl;
    }
    summary.close();
    
    cout << "Summary saved to: " << summary_file << endl;
    
    return 0;
}
