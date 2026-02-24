// Hyperparameter Tuning for ACO (Randomized Search)
// Tunes: num_ants, max_iterations, alpha, beta, evaporation, q0

#include "aco_solver.cpp"
#include <chrono>
#include <iomanip>
#include <numeric>
#include <random>

struct TuningResult {
    int num_ants;
    int max_iterations;
    double alpha;
    double beta;
    double evaporation;
    double q0;
    double avg_width;
    double best_width;
    double worst_width;
    double std_dev;
    double avg_time;
    int total_evaluations;  // num_ants * max_iterations for fair comparison
};

// Randomized Search CV for ACO
vector<TuningResult> randomized_search_aco(
    const string& dataset_name,
    const vector<PolygonType>& polygons,
    const map<int, int>& quantities,
    double sheet_height,
    const json& nfp_library,
    int n_items,
    int n_iter = 20,  // Number of random configurations to try
    int num_trials = 2  // Trials per configuration
) {
    vector<TuningResult> results;
    
    // Define (num_ants, max_iterations) pairs with similar computational budget
    // Budget = num_ants * max_iterations (roughly equal evaluations)
    vector<pair<int, int>> ant_iter_pairs;
    
    if (n_items < 33) {
        // Small instances: budget ~1000-5000 evaluations
        ant_iter_pairs = {
            {30, 150},
            {40, 125},
            {50, 100},
            {60, 75}
        };
    } else if (n_items < 66) {
        // Medium instances: budget ~600-2000 evaluations
        ant_iter_pairs = {
            {25, 40},
            {20, 50},
            {30, 30},
            {40, 25}
        };
    } else {
        // Large instances: budget ~600-2000 evaluations
        ant_iter_pairs = {
            {25, 40},
            {20, 50},
            {30, 30},
            {40, 25}
        };
    }
    
    cout << "\n========================================" << endl;
    cout << "Randomized Search for: " << dataset_name << endl;
    cout << "Items: " << n_items << endl;
    cout << "Tuning: num_ants, max_iterations, alpha, beta, evaporation, q0" << endl;
    cout << "========================================\n" << endl;
    
    // Define parameter distributions
    vector<double> alpha_vals = {1.0, 1.5, 2.0};
    vector<double> beta_vals = {1.0, 2.0, 3.0, 4.0};
    vector<double> evap_vals = {0.1, 0.2, 0.3};
    vector<double> q0_vals = {0.85, 0.9, 0.95};
    
    uniform_int_distribution<int> ant_iter_idx(0, ant_iter_pairs.size() - 1);
    
    random_device rd;
    mt19937 gen(rd());
    
    cout << "Random configurations: " << n_iter << endl;
    cout << "Trials per config: " << num_trials << endl;
    cout << "Total runs: " << (n_iter * num_trials) << "\n" << endl;
    
    for (int config_num = 1; config_num <= n_iter; config_num++) {
        // Sample random (num_ants, max_iterations) pair
        auto [num_ants, max_iterations] = ant_iter_pairs[ant_iter_idx(gen)];
        int total_evals = num_ants * max_iterations;
        
        // Sample random parameters
        double alpha = alpha_vals[uniform_int_distribution<int>(0, alpha_vals.size() - 1)(gen)];
        double beta = beta_vals[uniform_int_distribution<int>(0, beta_vals.size() - 1)(gen)];
        double evap = evap_vals[uniform_int_distribution<int>(0, evap_vals.size() - 1)(gen)];
        double q0 = q0_vals[uniform_int_distribution<int>(0, q0_vals.size() - 1)(gen)];
        
        cout << "Config " << config_num << "/" << n_iter 
             << ": ants=" << num_ants << ", iters=" << max_iterations 
             << " (evals=" << total_evals << ")"
             << ", α=" << fixed << setprecision(2) << alpha 
             << ", β=" << beta 
             << ", ρ=" << evap
             << ", q0=" << q0 << flush;
        
        // Run multiple trials
        vector<double> widths;
        vector<double> times;
        
        for (int trial = 0; trial < num_trials; trial++) {
            auto start_time = chrono::high_resolution_clock::now();
            
            // Create ACO with current parameters
            AntColonyOptSolver aco(
                polygons, quantities, sheet_height,
                num_ants, max_iterations, alpha, beta, evap, q0,
                42 + config_num * 100 + trial  // Unique seed
            );
            
            // Load NFP library into ACO
            stringstream nfp_log;
            aco.load_nfp_library(nfp_library, nfp_log);  // Silent load
            
            // Run ACO
            string temp_output = "temp_tune_aco_" + dataset_name + "_" + 
                                to_string(config_num) + "_" + 
                                to_string(trial) + ".txt";
            stringstream dummy_log;  // Silent execution
            auto placements = aco.solve(temp_output, dummy_log);
            double width = aco.get_width(placements);
            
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
            num_ants, max_iterations,
            alpha, beta, evap, q0,
            avg_width, best_width, worst_width, std_dev, avg_time,
            num_ants * max_iterations  // total evaluations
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
    string csv_filename = "tuning_aco_random_" + dataset_name + ".csv";
    ofstream csv(csv_filename);
    csv << "num_ants,max_iterations,total_evals,alpha,beta,evaporation,q0,"
        << "avg_width,best_width,worst_width,std_dev,avg_time_sec\n";
    for (const auto& r : results) {
        csv << r.num_ants << ","
            << r.max_iterations << ","
            << r.total_evaluations << ","
            << fixed << setprecision(3) << r.alpha << ","
            << r.beta << ","
            << r.evaporation << ","
            << r.q0 << ","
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
        cout << "    Num Ants: " << r.num_ants << endl;
        cout << "    Max Iterations: " << r.max_iterations << endl;
        cout << "    Total Evaluations: " << r.total_evaluations << endl;
        cout << "    Alpha (α): " << fixed << setprecision(2) << r.alpha << endl;
        cout << "    Beta (β): " << r.beta << endl;
        cout << "    Evaporation (ρ): " << r.evaporation << endl;
        cout << "    Q0: " << r.q0 << endl;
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
        cout << "Usage: " << argv[0] << " <dataset_name> [n_iter]" << endl;
        cout << "  n_iter: number of random configs (default: 20)" << endl;
        cout << "Example: " << argv[0] << " swim 30" << endl;
        return 1;
    }
    
    string dataset_name = argv[1];
    int n_iter = (argc >= 3) ? atoi(argv[2]) : 20;
    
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
    
    // Run randomized search
    cout << "Running ACO RANDOMIZED SEARCH..." << endl;
    auto results = randomized_search_aco(
        dataset_name,
        polygon_types,
        quantities,
        sheet_height,
        nfp_json,
        n_items,
        n_iter,  // Number of random configurations
        2  // 2 trials per configuration
    );
    
    // Print top results
    print_top_results(results, 10);
    
    // Save summary
    string summary_file = "tuning_aco_summary_" + dataset_name + ".txt";
    ofstream summary(summary_file);
    summary << "ACO Randomized Search Results for: " << dataset_name << endl;
    summary << "======================================\n" << endl;
    summary << "Dataset Info:" << endl;
    summary << "  Items: " << n_items << endl;
    summary << "  Tuned Parameters: num_ants, max_iterations, alpha, beta, evaporation, q0" << endl;
    summary << "  Random Configurations: " << n_iter << endl;
    summary << "  Trials per Config: 2\n" << endl;
    
    summary << "Top 10 Configurations:\n" << endl;
    for (int i = 0; i < min(10, (int)results.size()); i++) {
        const auto& r = results[i];
        summary << "Rank " << (i + 1) << ": "
                << "ants=" << r.num_ants << ", iters=" << r.max_iterations 
                << " (evals=" << r.total_evaluations << ")"
                << ", α=" << fixed << setprecision(2) << r.alpha
                << ", β=" << r.beta
                << ", ρ=" << r.evaporation
                << ", q0=" << r.q0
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
