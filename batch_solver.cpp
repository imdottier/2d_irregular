#include <iostream>
#include <vector>
#include <map>
#include <string>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <ctime>
#include <csignal>
#include <cmath>
#include <omp.h>
#include <nlohmann/json.hpp>

using json = nlohmann::json;
using namespace std;
using namespace std::filesystem;

// Forward declarations from genetic_algo.cpp
struct Point;
struct PolygonType;
struct Placement;
class GeneticAlgorithmSolver;

class GeneticAlgorithmSolver2;

class AntColonyOptSolver;

// Include the genetic_algo implementation
// #include "genetic_algo.cpp"
// #include "genetic_algo_2.cpp"  // Alternative GA implementation
//#include "genetic_algo_with_layer.cpp"  // GA with layering support
#include "ga_solver.cpp"
#include "aco_solver.cpp"

struct SolutionResult {
    string dataset_name;
    double width;
    double board_height;
    int num_items;
    double execution_time_sec;
    bool success;
    double optimal_width;
    int score;  // optimal/achieved * 100
    double usage_percentage;  // (total_item_area / (width * height)) * 100
    double total_item_area;
};

// Global variables for signal handling
vector<SolutionResult>* global_results = nullptr;
string global_logs_dir = "";
int global_pop_size = 0;
int global_gens = 0;
double global_mut_rate = 0;
double global_cross_rate = 0;
int global_elitism = 0;
int global_seed = 0;
int global_base_seed = 0;  // Add base seed for signal handler

// Solver selection - Change this function to switch between solvers
enum class SolverType {
    GA,    // Genetic Algorithm (GeneticAlgorithmSolver2)
    ACO    // Ant Colony Optimization (AntColonyOptSolver)
};

SolverType get_solver() {
    return SolverType::GA;   // Uncomment to use Genetic Algorithm
    // return SolverType::ACO;     // Current: Ant Colony Optimization
}

SolverType CURRENT_SOLVER = get_solver();

vector<string> skipping_datasets = {
    "blaz_parsed.json",
    "dagli_parsed.json",
    "fu_parsed.json",
    "han_parsed.json",
    "mao_parsed.json",
    "marques_parsed.json",
    "trousers_parsed.json",
    "albano_parsed.json",
    // "swim_parsed.json",
    "shirts_parsed.json"
}; // Example dataset to skip

// Toggle for adaptive vs fixed parameters
bool USE_ADAPTIVE_PARAMS = true;  // Set to false for testing with fixed params

void write_summary_file(const vector<SolutionResult>& results, const string& logs_dir,
                       int pop_size, int gens, double mut_rate, double cross_rate, 
                       int elitism, int seed, bool interrupted = false, int base_seed = 0) {
    // Create logs directory if it doesn't exist
    create_directories(logs_dir);
    
    // Generate filename with timestamp
    auto now = chrono::system_clock::now();
    auto time_t_now = chrono::system_clock::to_time_t(now);
    auto tm_now = *localtime(&time_t_now);
    
    stringstream ss;
    ss << logs_dir << "/summary-"
       << put_time(&tm_now, "%Y%m%d-%H%M%S")
       << ".txt";
    string summary_file = ss.str();
    
    ofstream out(summary_file);
    
    out << "2D Irregular Nesting - Batch Solver Summary" << endl;
    if (interrupted) {
        out << "*** INTERRUPTED - Partial Results ***" << endl;
    }
    out << string(80, '=') << endl;
    out << endl;
    
    out << "To reproduce this run, use: ./batch_solver " << base_seed << endl;
    out << endl;
    
    if (USE_ADAPTIVE_PARAMS) {
        if (CURRENT_SOLVER == SolverType::GA) {
            out << "Solver: Genetic Algorithm (GA)" << endl;
            out << "GA Parameters: ADAPTIVE (based on item count)" << endl;
            out << "  - Small datasets (< 33 items): pop=150, gen=100, mut=0.3" << endl;
            out << "  - Medium datasets (33-65 items): pop=100, gen=80, mut=0.25" << endl;
            out << "  - Large datasets (66+ items): pop=100, gen=100, mut=0.3" << endl;
        } else {
            out << "Solver: Ant Colony Optimization (ACO)" << endl;
            out << "ACO Parameters: ADAPTIVE (based on item count)" << endl;
            out << "  - Small datasets (< 33 items): ants=20, iters=100" << endl;
            out << "  - Medium datasets (33-65 items): ants=25, iters=80" << endl;
            out << "  - Large datasets (66+ items): ants=30, iters=60" << endl;
            out << "  - alpha=1.0, beta=2.0, evaporation=0.1, q0=0.9" << endl;
        }
    } else {
        if (CURRENT_SOLVER == SolverType::GA) {
            out << "Solver: Genetic Algorithm (GA)" << endl;
            out << "GA Parameters: FIXED" << endl;
            out << "  Population Size: " << pop_size << endl;
            out << "  Generations: " << gens << endl;
            out << "  Mutation Rate: " << mut_rate << endl;
            out << "  Crossover Rate: " << cross_rate << endl;
            out << "  Elitism: " << elitism << endl;
        } else {
            out << "Solver: Ant Colony Optimization (ACO)" << endl;
            out << "ACO Parameters: FIXED" << endl;
            out << "  Num Ants: " << pop_size << endl;
            out << "  Max Iterations: " << gens << endl;
        }
    }
    out << "  Random Seed: " << seed << endl;
    out << endl;
    
    out << string(80, '=') << endl;
    out << "Results:" << endl;
    out << string(80, '-') << endl;
    out << left << setw(15) << "Dataset" 
        << right << setw(10) << "Width"
        << right << setw(10) << "Optimal"
        << right << setw(8) << "Score"
        << right << setw(10) << "Usage%"
        << right << setw(8) << "Items"
        << right << setw(10) << "Time(s)"
        << right << setw(10) << "Status" << endl;
    out << string(80, '-') << endl;
    
    int successful = 0;
    double total_time = 0;
    double total_score = 0.0;
    double avg_usage = 0.0;
    
    for (const auto& r : results) {
        out << left << setw(15) << r.dataset_name
            << right << setw(10) << fixed << setprecision(2) << r.width
            << right << setw(10) << fixed << setprecision(2) << r.optimal_width
            << right << setw(8) << r.score
            << right << setw(10) << fixed << setprecision(1) << r.usage_percentage
            << right << setw(8) << r.num_items
            << right << setw(10) << fixed << setprecision(2) << r.execution_time_sec
            << right << setw(10) << (r.success ? "OK" : "FAILED") << endl;
        
        if (r.success) {
            successful++;
            total_score += r.score;
            avg_usage += r.usage_percentage;
        }
        total_time += r.execution_time_sec;
    }
    
    out << string(80, '-') << endl;
    out << "\nSummary:" << endl;
    out << "  Total datasets: " << results.size() << endl;
    out << "  Successful: " << successful << endl;
    out << "  Failed: " << (results.size() - successful) << endl;
    if (interrupted) {
        out << "  Status: INTERRUPTED" << endl;
    }
    if (successful > 0) {
        out << "  Total Score: " << (int)(total_score) << " / " << results.size() * 100 << endl;
        out << "  Average Score: " << (int)(total_score / successful) << endl;
        out << "  Average Usage: " << fixed << setprecision(1) << (avg_usage / successful) << "%" << endl;
    }
    out << "  Total time: " << fixed << setprecision(2) << total_time << "s" << endl;
    if (!results.empty()) {
        out << "  Average time: " << fixed << setprecision(2) << (total_time / results.size()) << "s" << endl;
    }
    
    out.close();
    
    // Print to console
    cout << "\n" << string(80, '=') << endl;
    cout << "Summary written to: " << summary_file << endl;
    cout << "  Successful: " << successful << "/" << results.size() << endl;
    if (successful > 0) {
        cout << "  Total Score: " << (int)(total_score) << endl;
        cout << "  Average Score: " << (int)(total_score / successful) << endl;
        cout << "  Average Usage: " << fixed << setprecision(1) << (avg_usage / successful) << "%" << endl;
    }
    cout << "  Total time: " << fixed << setprecision(2) << total_time << "s" << endl;
}

void signal_handler(int signum) {
    cout << "\n\n*** Interrupt signal received ***" << endl;
    cout << "Writing partial results..." << endl;
    
    if (global_results != nullptr && !global_results->empty()) {
        write_summary_file(*global_results, global_logs_dir, 
                          global_pop_size, global_gens, global_mut_rate,
                          global_cross_rate, global_elitism, global_seed, true, global_base_seed);
    }
    
    cout << "Exiting..." << endl;
    exit(signum);
}

class BatchSolver {
private:
    string input_dir;
    string output_dir;
    string logs_dir;
    string run_time_logs_dir;  // Individual TC logs directory with timestamp
    
    // Default GA parameters (can be overridden per dataset)
    int default_population_size;
    double default_mutation_rate;
    double default_crossover_rate;
    int default_generations;
    int default_elitism;
    int base_seed;  // Base seed for reproducibility
    mt19937 seed_generator;  // RNG for generating unique seeds per run
    
public:
    BatchSolver(
        const string& in_dir = "cleaned",
        const string& out_dir = "solutions",
        const string& log_dir = "logs",
        int pop_size = 50,
        double mut_rate = 0.1,
        double cross_rate = 0.7,
        int gens = 100,
        int elit = 5,
        int random_seed = 42
    ) : input_dir(in_dir), output_dir(out_dir), logs_dir(log_dir),
        default_population_size(pop_size), default_mutation_rate(mut_rate),
        default_crossover_rate(cross_rate), default_generations(gens),
        default_elitism(elit), base_seed(random_seed), seed_generator(random_seed) {
        
        // Create timestamped run_time directory
        auto now = chrono::system_clock::now();
        auto time_t_now = chrono::system_clock::to_time_t(now);
        auto tm_now = *localtime(&time_t_now);
        
        stringstream ss;
        ss << log_dir << "/run_time-"
           << put_time(&tm_now, "%Y%m%d-%H%M%S");
        run_time_logs_dir = ss.str();
        
        // Create output and logs directories if they don't exist
        create_directories(output_dir);
        create_directories(logs_dir);
        create_directories(run_time_logs_dir);  // Create timestamped run_time subdirectory
    }
    
    vector<SolutionResult> solve_all() {
        vector<SolutionResult> results;
        global_results = &results; // Set global pointer for signal handler
        global_base_seed = base_seed; // Set global base seed for signal handler
        
        // Register signal handler for Ctrl+C
        signal(SIGINT, signal_handler);
        
        try {
            // Find all JSON files in input directory
            vector<string> json_files;
            for (const auto& entry : directory_iterator(input_dir)) {
                if (entry.path().extension() == ".json") {
                    if (find(skipping_datasets.begin(), skipping_datasets.end(), entry.path().filename().string()) == skipping_datasets.end()) {
                        json_files.push_back(entry.path().filename().string());
                    }
                }
            }
            
            if (json_files.empty()) {
                cout << "No JSON files found in " << input_dir << "/" << endl;
                write_summary_file(results, logs_dir, 0, 0, 0, 0, 0, base_seed, false, base_seed);
                return results;
            }
            
            cout << "Found " << json_files.size() << " dataset(s) to solve" << endl;
            cout << string(80, '=') << endl;
            
            // Sort files alphabetically
            sort(json_files.begin(), json_files.end());
            
            // Solve each dataset in parallel using OpenMP
            #pragma omp parallel for schedule(dynamic)
            for (size_t i = 0; i < json_files.size(); i++) {
                const auto& filename = json_files[i];
                string input_path = input_dir + "/" + filename;
                
                // Extract dataset name (remove _parsed.json)
                string dataset_name = filename;
                size_t pos = dataset_name.find("_parsed.json");
                if (pos != string::npos) {
                    dataset_name = dataset_name.substr(0, pos);
                } else {
                    pos = dataset_name.find(".json");
                    if (pos != string::npos) {
                        dataset_name = dataset_name.substr(0, pos);
                    }
                }
                
                string output_path = output_dir + "/" + dataset_name + ".txt";
                string tc_log_file = run_time_logs_dir + "/" + dataset_name + ".txt";
                
                #pragma omp critical
                {
                    cout << "\n[Thread " << omp_get_thread_num() << "] ";
                    cout << "Processing: " << dataset_name << endl;
                    cout << string(80, '-') << endl;
                }
                
                auto result = solve_single(input_path, output_path, dataset_name, tc_log_file);
                
                #pragma omp critical
                {
                    results.push_back(result);
                    
                    if (result.success) {
                        cout << "✓ Solved: " << dataset_name << endl;
                        cout << "  Width: " << fixed << setprecision(2) << result.width;
                        if (result.optimal_width > 0) {
                            cout << " (optimal: " << result.optimal_width << ", score: " << result.score << ")";
                        }
                        cout << endl;
                        cout << "  Usage: " << fixed << setprecision(1) << result.usage_percentage << "%" << endl;
                        cout << "  Items: " << result.num_items << endl;
                        cout << "  Time: " << fixed << setprecision(2) << result.execution_time_sec << "s" << endl;
                    } else {
                        cout << "✗ Failed: " << dataset_name << endl;
                    }
                }
            }
            
            cout << "\n" << string(80, '=') << endl;
            cout << "All datasets processed!" << endl;
            
        } catch (...) {
            // Write summary even if exception occurs
            write_summary_file(results, logs_dir, 0, 0, 0, 0, 0, base_seed, true, base_seed);
            throw;
        }
        
        // Write summary on successful completion
        // Note: params vary per dataset, so we just use 0 for summary
        write_summary_file(results, logs_dir, 0, 0, 0, 0, 0, base_seed, false, base_seed);
        
        return results;
    }
    
private:
    SolutionResult solve_single(const string& input_file, const string& output_file, 
                                const string& dataset_name, const string& tc_log_file) {
        SolutionResult result;
        result.dataset_name = dataset_name;
        result.success = false;
        result.width = 0.0;
        
        // Generate DETERMINISTIC seed based on dataset name hash + base_seed
        // This ensures same dataset always gets same seed regardless of thread execution order
        hash<string> hasher;
        int seed = (base_seed + (int)(hasher(dataset_name) % 1000000)) % 999999 + 1;
        
        result.num_items = 0;
        result.execution_time_sec = 0.0;
        result.optimal_width = 0.0;
        result.score = 0;
        result.usage_percentage = 0.0;
        result.total_item_area = 0.0;
        
        // Open log file for this test case
        ofstream tc_log(tc_log_file);
        tc_log << "Dataset: " << dataset_name << endl;
        tc_log << string(80, '=') << endl;
        tc_log << "  Random seed for this run: " << seed << endl;
        
        auto start = chrono::high_resolution_clock::now();
        
        try {
            // Load JSON data
            ifstream f(input_file);
            if (!f.is_open()) {
                throw runtime_error("Cannot open file: " + input_file);
            }
            
            json data = json::parse(f);
            f.close();
            
            double board_height = data["board"]["height"];
            result.board_height = board_height;
            
            // Get optimal width if available
            if (data.contains("best_solution") && data["best_solution"].contains("solution_width")) {
                result.optimal_width = data["best_solution"]["solution_width"];
            }
            
            // Load polygon types and calculate total area
            vector<PolygonType> polygon_types;
            map<int, int> quantities;
            map<int, double> shape_areas;  // Store area for each shape
            
            for (const auto& piece : data["pieces"]) {
                PolygonType pt;
                pt.shape_id = piece["id"];
                
                for (const auto& angle : piece["allowed_orientations"]) {
                    pt.allowed_orientations.push_back((int)(angle.get<double>() / 90.0));
                }
                
                for (const auto& v : piece["vertices"]) {
                    pt.vertices.push_back(Point(v[0], v[1]));
                }
                
                // Calculate area using shoelace formula
                double area = 0.0;
                int n = pt.vertices.size();
                for (int i = 0; i < n; i++) {
                    int j = (i + 1) % n;
                    area += pt.vertices[i].x * pt.vertices[j].y;
                    area -= pt.vertices[j].x * pt.vertices[i].y;
                }
                area = abs(area) / 2.0;
                shape_areas[pt.shape_id] = area;
                
                polygon_types.push_back(pt);
                quantities[pt.shape_id] = piece["quantity"];
            }
            
            // Count total items and total area
            int total_items = 0;
            double total_area = 0.0;
            for (const auto& [id, qty] : quantities) {
                total_items += qty;
                total_area += shape_areas[id] * qty;
            }
            result.num_items = total_items;
            result.total_item_area = total_area;
            
            // Solve based on selected solver type
            if (CURRENT_SOLVER == SolverType::GA) {
                // Get GA parameters: either adaptive or use defaults
                GeneticAlgorithmSolver2::GAParams params;
                if (USE_ADAPTIVE_PARAMS) {
                    params = GeneticAlgorithmSolver2::get_params_for_items(total_items);
                    tc_log << "  GA Auto-selected params: pop=" << params.population_size
                        << ", gen=" << params.generations
                        << ", mut=" << fixed << setprecision(2) << params.mutation_rate << endl;
                } else {
                    params.population_size = default_population_size;
                    params.generations = default_generations;
                    params.mutation_rate = default_mutation_rate;
                    params.crossover_rate = default_crossover_rate;
                    params.elitism = default_elitism;
                    tc_log << "  GA Using fixed params: pop=" << params.population_size 
                         << ", gen=" << params.generations 
                         << ", mut=" << fixed << setprecision(2) << params.mutation_rate << endl;
                }
                
                // Update global variables for signal handler with current params
                global_logs_dir = logs_dir;
                global_pop_size = params.population_size;
                global_gens = params.generations;
                global_mut_rate = params.mutation_rate;
                global_cross_rate = params.crossover_rate;
                global_elitism = params.elitism;
                global_seed = seed;
                
                // Create GA solver
                GeneticAlgorithmSolver2 solver(
                    polygon_types,
                    quantities,
                    board_height,
                    params.population_size,
                    params.mutation_rate,
                    params.crossover_rate,
                    params.generations,
                    params.elitism,
                    seed
                );
                
                // Load NFPs and solve
                solver.load_nfp_library(data["nfps"], tc_log);
                auto placements = solver.solve(output_file, tc_log);
                
                auto end = chrono::high_resolution_clock::now();
                chrono::duration<double> duration = end - start;
                
                result.success = true;
                result.num_items = placements.size();
                result.width = solver.get_width(placements);
                result.execution_time_sec = duration.count();
                
            } else {  // ACO
                // Get ACO parameters: either adaptive or use defaults
                AntColonyOptSolver::ACOParams params;
                if (USE_ADAPTIVE_PARAMS) {
                    params = AntColonyOptSolver::get_params_for_items(total_items);
                    tc_log << "  ACO Auto-selected params: ants=" << params.num_ants
                        << ", iters=" << params.max_iterations
                        << ", alpha=" << fixed << setprecision(1) << params.alpha
                        << ", beta=" << params.beta << endl;
                } else {
                    params.num_ants = default_population_size;
                    params.max_iterations = default_generations;
                    params.alpha = 1.0;
                    params.beta = 2.0;
                    params.evaporation = 0.1;
                    params.q0 = 0.9;
                    tc_log << "  ACO Using fixed params: ants=" << params.num_ants 
                         << ", iters=" << params.max_iterations << endl;
                }
                
                // Update global variables for signal handler
                global_logs_dir = logs_dir;
                global_pop_size = params.num_ants;
                global_gens = params.max_iterations;
                global_seed = seed;
                
                // Create ACO solver
                AntColonyOptSolver solver(
                    polygon_types,
                    quantities,
                    board_height,
                    params.num_ants,
                    params.max_iterations,
                    params.alpha,
                    params.beta,
                    params.evaporation,
                    params.q0,
                    seed
                );
                
                // Load NFPs and solve
                solver.load_nfp_library(data["nfps"], tc_log);
                auto placements = solver.solve(output_file, tc_log);
                
                auto end = chrono::high_resolution_clock::now();
                chrono::duration<double> duration = end - start;
                
                result.success = true;
                result.num_items = placements.size();
                result.width = solver.get_width(placements);
                result.execution_time_sec = duration.count();
            }
            
            // Calculate usage percentage
            if (result.width > 0 && board_height > 0) {
                result.usage_percentage = (total_area / (result.width * board_height)) * 100.0;
            }
            
            // Calculate score
            if (result.optimal_width > 0 && result.width > 0) {
                result.score = (int)((result.optimal_width / result.width) * 100.0);
            }
            
        } catch (const exception& e) {
            auto end = chrono::high_resolution_clock::now();
            chrono::duration<double> duration = end - start;
            result.execution_time_sec = duration.count();
            
            tc_log << "Error processing " << dataset_name << ": " << e.what() << endl;
        }
        
        // Write final results to log file
        tc_log << string(80, '=') << endl;
        tc_log << "\nFinal Results:" << endl;
        tc_log << "  Width: " << fixed << setprecision(2) << result.width << endl;
        if (result.optimal_width > 0) {
            tc_log << "  Optimal: " << fixed << setprecision(2) << result.optimal_width << endl;
            tc_log << "  Score: " << result.score << endl;
        }
        tc_log << "  Usage: " << fixed << setprecision(1) << result.usage_percentage << "%" << endl;
        tc_log << "  Items: " << result.num_items << endl;
        tc_log << "  Time: " << fixed << setprecision(2) << result.execution_time_sec << "s" << endl;
        tc_log << "  Status: " << (result.success ? "SUCCESS" : "FAILED") << endl;
        tc_log.close();
        
        return result;
    }
};

int main(int argc, char* argv[]) {
    cout << "2D Irregular Nesting - Batch Solver" << endl;
    cout << string(80, '=') << endl;
    if (CURRENT_SOLVER == SolverType::GA) {
        cout << "Selected Solver: Genetic Algorithm (GA)" << endl;
    } else {
        cout << "Selected Solver: Ant Colony Optimization (ACO)" << endl;
    }
    if (USE_ADAPTIVE_PARAMS) {
        cout << "Using ADAPTIVE parameters based on dataset size" << endl;
    } else {
        cout << "Using FIXED parameters for all datasets" << endl;
    }
    
    // Parse command line arguments for base seed
    int base_seed = time(nullptr);  // Default: random based on time
    if (argc > 1) {
        base_seed = atoi(argv[1]);
        cout << "Using provided base seed: " << base_seed << endl;
    } else {
        cout << "Using time-based base seed: " << base_seed << endl;
        cout << "  (To reproduce this run, use: ./batch_solver " << base_seed << ")" << endl;
    }
    
    cout << string(80, '=') << endl;
    
    // Create batch solver with appropriate directory names
    string output_dir = (CURRENT_SOLVER == SolverType::GA) ? "test_ga_with_memetic_2" : "test_aco";
    string logs_dir = (CURRENT_SOLVER == SolverType::GA) ? "logs_ga_with_memetic" : "logs_aco";
    
    // Create batch solver
    // When USE_ADAPTIVE_PARAMS=false, these params will be used for all datasets
    BatchSolver solver(
        "cleaned",      // input directory
        output_dir,     // output directory (ga or aco)
        logs_dir,       // logs directory (ga or aco)
        20,             // population_size/num_ants (used when USE_ADAPTIVE_PARAMS=false)
        0.1,            // mutation_rate (used when USE_ADAPTIVE_PARAMS=false for GA)
        0.7,            // crossover_rate (for GA)
        2,              // generations/iterations (used when USE_ADAPTIVE_PARAMS=false)
        5,              // elitism (for GA)
        base_seed       // Base seed: from command line or time(nullptr)
    );
    
    // Solve all datasets
    auto results = solver.solve_all();
    
    return 0;
}
