#include "graph.h"
#include "solver.h"
#include "reduce.h"
#include "training.h"
#include "grid_search.h"
#include <iostream>
#include <time.h>
#include <sys/time.h>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>
#include <limits>
#include <sys/stat.h>
#include <dirent.h>
#include <cstring>
#include <set>

// =============================================================================
// Utilities
// =============================================================================
std::string ToString(int value, int digitsCount) {
    std::ostringstream os;
    os << std::setfill('0') << std::setw(digitsCount) << value;
    return os.str();
}

double get_wall_time() {
    struct timeval time;
    if (gettimeofday(&time, NULL)) return 0;
    return (double)time.tv_sec + (double)time.tv_usec * 1e-6;
}

// =============================================================================
// Classification metrics
// =============================================================================
struct Metrics {
    long long TP=0, FP=0, TN=0, FN=0;
    double accuracy()  const {
        long long t = TP+FP+TN+FN;
        return t>0 ? (double)(TP+TN)/t : 0.0;
    }
    double precision() const { return (TP+FP)>0 ? (double)TP/(TP+FP) : 0.0; }
    double recall()    const { return (TP+FN)>0 ? (double)TP/(TP+FN) : 0.0; }
    double f1()        const {
        double p=precision(), r=recall();
        return (p+r)>0 ? 2.0*p*r/(p+r) : 0.0;
    }
};

Metrics compute_metrics(const TSP::Graph& graph, const TSP::Reduce& reduce) {
    Metrics m;
    const auto n = graph.size();
    for (auto i = 0u; i < n; ++i)
        for (auto j = i+1; j < n; ++j) {
            bool predicted = reduce.get_predicted_value(i, j);
            bool optimal   = graph.get_optimal_value(i, j);
            if      ( predicted &&  optimal) ++m.TP;
            else if ( predicted && !optimal) ++m.FP;
            else if (!predicted &&  optimal) ++m.FN;
            else                             ++m.TN;
        }
    return m;
}

void print_metrics(const Metrics& m, const std::string& label="") {
    if (!label.empty()) std::cout << "  [" << label << "]\n";
    std::cout << std::fixed << std::setprecision(4)
              << "  TP=" << m.TP << " FP=" << m.FP
              << " TN=" << m.TN << " FN=" << m.FN << "\n"
              << "  Accuracy  : " << m.accuracy()  << "\n"
              << "  Precision : " << m.precision() << "\n"
              << "  Recall    : " << m.recall()    << "\n"
              << "  F1        : " << m.f1()        << "\n";
}

// =============================================================================
// Aggregate metrics
// =============================================================================
struct AggMetrics {
    long long TP=0,FP=0,TN=0,FN=0;
    double sum_acc=0,sum_prec=0,sum_rec=0,sum_f1=0;
    double sum_t_read=0, sum_t_sample=0, sum_t_reduce=0,
           sum_t_solve=0, sum_t_total=0;
    double sum_gap_pct=0;
    int    gap_count=0;
    int    optimal_count=0;
    int    feasible_count=0;
    int    no_sol_count=0;
    int count=0;

    void add(const Metrics& m,
             double t_read, double t_sample, double t_reduce,
             double t_solve, double t_total,
             double gap_pct, bool is_optimal_flag, bool has_solution)
    {
        TP+=m.TP; FP+=m.FP; TN+=m.TN; FN+=m.FN;
        sum_acc  += m.accuracy();
        sum_prec += m.precision();
        sum_rec  += m.recall();
        sum_f1   += m.f1();
        sum_t_read   += t_read;
        sum_t_sample += t_sample;
        sum_t_reduce += t_reduce;
        sum_t_solve  += t_solve;
        sum_t_total  += t_total;
        if (gap_pct >= 0.0) { sum_gap_pct += gap_pct; ++gap_count; }
        if (!has_solution)        ++no_sol_count;
        else if (is_optimal_flag) ++optimal_count;
        else                      ++feasible_count;
        ++count;
    }

    double macro_accuracy()  const { return count>0?sum_acc/count:0; }
    double macro_precision() const { return count>0?sum_prec/count:0; }
    double macro_recall()    const { return count>0?sum_rec/count:0; }
    double macro_f1()        const { return count>0?sum_f1/count:0; }
    double micro_accuracy()  const {
        long long t=TP+FP+TN+FN; return t>0?(double)(TP+TN)/t:0; }
    double micro_precision() const { return (TP+FP)>0?(double)TP/(TP+FP):0; }
    double micro_recall()    const { return (TP+FN)>0?(double)TP/(TP+FN):0; }
    double micro_f1()        const {
        double p=micro_precision(),r=micro_recall();
        return (p+r)>0?2.0*p*r/(p+r):0; }
    double avg_gap_pct()  const { return gap_count>0?sum_gap_pct/gap_count:0; }
    double avg_t_read()   const { return count>0?sum_t_read/count:0; }
    double avg_t_sample() const { return count>0?sum_t_sample/count:0; }
    double avg_t_reduce() const { return count>0?sum_t_reduce/count:0; }
    double avg_t_solve()  const { return count>0?sum_t_solve/count:0; }
    double avg_t_total()  const { return count>0?sum_t_total/count:0; }
};

void print_agg(const AggMetrics& a, const std::string& label) {
    std::cout << "\n  ---- Summary for " << label
              << " (" << a.count << " instances) ----\n"
              << std::fixed << std::setprecision(4)
              << "  Macro  acc=" << a.macro_accuracy()
              << "  prec="  << a.macro_precision()
              << "  rec="   << a.macro_recall()
              << "  F1="    << a.macro_f1()  << "\n"
              << "  Micro  acc=" << a.micro_accuracy()
              << "  prec="  << a.micro_precision()
              << "  rec="   << a.micro_recall()
              << "  F1="    << a.micro_f1()  << "\n"
              << "  Solver status : optimal=" << a.optimal_count
              << "  feasible=" << a.feasible_count
              << "  no_sol="  << a.no_sol_count << "\n"
              << "  Avg gap (%)   : " << a.avg_gap_pct()
              << "  (over " << a.gap_count << " instances with known optimum)\n"
              << "  Avg time (s)  : read=" << a.avg_t_read()
              << "  sample=" << a.avg_t_sample()
              << "  reduce=" << a.avg_t_reduce()
              << "  solve="  << a.avg_t_solve()
              << "  total="  << a.avg_t_total() << "\n";
}

// =============================================================================
// Constants (original MATILDA mode)
// =============================================================================
static const std::vector<std::string> ALL_INSTANCES = {
    "LKCChard","CLKeasy","CLKhard","hardCLK-easyLKCC",
    "LKCCeasy","CLKeasy","random","easyCLK-hardLKCC"};

static const std::string INSTANCE_BASE_DIR = "../TSP_MATILDA/";
static const std::string OUTPUT_DIR        = "../results/";
static const int TOTAL_FILES        = 190;
static const int TRAIN_FILES        = 50;
static const int TRAIN_TEST_FILES   = 140;
static const int OTHER_TEST_FILES   = 190;
static const int RANDOM_SEED        = 42;
static constexpr double MIN_SOLVER_TIME = 50.0;

static bool is_valid_instance(const std::string& name) {
    for (const auto& s : ALL_INSTANCES)
        if (s == name) return true;
    return false;
}

static std::string model_name_for(const std::string& instance) {
    return "train_model_" + instance;
}

// =============================================================================
// Training
// =============================================================================
void run_training(const std::string& train_instance) {
    using namespace TSP;
    const std::string mname = model_name_for(train_instance);
    std::cout << "\n========================================\n"
              << "TRAINING on instance: " << train_instance << "\n"
              << "Model will be saved as: " << mname << "\n"
              << "Training files: " << TRAIN_FILES << " (indices 000 to "
              << ToString(TRAIN_FILES-1, 3) << ")\n"
              << "========================================\n";
    std::vector<std::string> fnames;
    fnames.reserve(TRAIN_FILES);
    for (int i = 0; i < TRAIN_FILES; ++i) fnames.push_back(ToString(i, 3));
    Training t(fnames, INSTANCE_BASE_DIR + train_instance + "/");
    t.set_model_name(mname);
    t.generate_autologistic_model();
    std::cout << "Training complete. Model saved: " << mname << "\n";
}

// =============================================================================
// Testing (MATILDA mode — unchanged from original)
// =============================================================================
void run_testing(const std::string&      test_instance,
                 const std::string&      train_instance,
                 double                  cutoff,
                 const TSP::SolverParams solver_params = TSP::SolverParams{},
                 double                  threshold     = 0.30,
                 const std::string&      model_name    = "train_model",
                 int                     top_k         = 30)
{
    using namespace TSP;
    const bool is_self_test = (test_instance == train_instance);
    const int  n_test_files = is_self_test ? TRAIN_TEST_FILES : OTHER_TEST_FILES;

    std::cout << "\n========================================\n"
              << "TESTING on instance : " << test_instance  << "\n"
              << "Trained on instance : " << train_instance << "\n"
              << "LR model file       : " << model_name     << "\n"
              << "LR threshold        : " << threshold      << "\n"
              << "Test files          : " << n_test_files
              << (is_self_test ? " (held-out split: files 100..189)"
                               : " (all 190 files — cross-instance)")
              << "\n========================================\n";

    const std::string test_dir = INSTANCE_BASE_DIR + test_instance + "/";

    std::string thr_tag;
    { std::ostringstream os; os << std::fixed << std::setprecision(2) << threshold;
      if (os.str() != "0.40") thr_tag = "__thr_" + os.str(); }
    std::string topk_tag;
    if (top_k != 10) topk_tag = "__K_" + std::to_string(top_k);

    const std::string tag = "train_" + train_instance + "__test_" + test_instance
                          + thr_tag + topk_tag;

    { std::string cmd = "mkdir -p " + OUTPUT_DIR; system(cmd.c_str()); }

    const std::string obj_csv     = OUTPUT_DIR + tag + "_res_obj.csv";
    const std::string time_csv    = OUTPUT_DIR + tag + "_res_time.csv";
    const std::string metrics_csv = OUTPUT_DIR + tag + "_res_metrics.csv";

    { std::ofstream f(obj_csv, std::ios::trunc);
      if (!f) { std::cerr << "Cannot open " << obj_csv << "\n"; return; }
      f << "file,|E|,Y_s,|E_s|,opt_obj,Y,gap_abs,gap_pct,mip_gap_pct,bb_nodes,status\n"; }
    { std::ofstream f(time_csv, std::ios::trunc);
      if (!f) { std::cerr << "Cannot open " << time_csv << "\n"; return; }
      f << "file,t_read,t_sample,t_reduce,t_solve,t_total\n"; }
    { std::ofstream f(metrics_csv, std::ios::trunc);
      if (!f) { std::cerr << "Cannot open " << metrics_csv << "\n"; return; }
      f << "file,TP,FP,TN,FN,accuracy,precision,recall,F1\n"; }

    std::vector<std::string> test_fnames;
    test_fnames.reserve(n_test_files);
    if (is_self_test) {
        for (int i = TRAIN_FILES; i < TOTAL_FILES; ++i)
            test_fnames.push_back(ToString(i, 3));
    } else {
        std::vector<int> all_idx(TOTAL_FILES);
        std::iota(all_idx.begin(), all_idx.end(), 0);
        std::mt19937 rng(RANDOM_SEED);
        std::shuffle(all_idx.begin(), all_idx.end(), rng);
        for (int i = 0; i < n_test_files; ++i)
            test_fnames.push_back(ToString(all_idx[i], 3));
    }

    std::cout << "  Test files (" << n_test_files << "): ";
    for (const auto& fn : test_fnames) std::cout << fn << " ";
    std::cout << "\n";

    AggMetrics agg;
    int skipped = 0;

    for (const auto& fname : test_fnames) {
        std::cout << "\n--- [" << test_instance << "] file " << fname << " ---\n";
        try {
            double w0 = get_wall_time();
            const auto graph     = Graph(fname, test_dir);
            const auto n         = graph.size();
            auto       num_edges = (std::uint64_t)n * (n - 1);
            double w1 = get_wall_time();
            std::cout << "Read time      : " << w1-w0 << "s  |E|=" << num_edges << "\n";

            auto reduce = Reduce(graph, threshold, model_name, false, top_k);
            double w2 = get_wall_time();
            std::cout << "Sampling time  : " << w2-w1 << "s  best_obj="
                      << reduce.get_objective_value_sampling() << "\n";

            reduce.removing_variables_logistic_regression();
            double w3 = get_wall_time();
            std::cout << "Reduction time : " << w3-w2 << "s  |E_s|="
                      << reduce.get_reduced_problem_size() << "\n";

            Metrics m = compute_metrics(graph, reduce);
            print_metrics(m, "LR prediction vs optimal tour");

            double elapsed = w3 - w0;
            double rc      = std::max(MIN_SOLVER_TIME, cutoff - elapsed);
            auto solver = Solver(graph, reduce, rc, solver_params);
            solver.solve_tsp_cplex();

            double best_obj = solver.get_objective_value();
            double w4 = get_wall_time();
            double t_solve = w4 - w3, t_total = w4 - w0;

            std::cout << "Solver obj     : ";
            if (best_obj == std::numeric_limits<double>::max())
                std::cout << "NO SOLUTION FOUND\n";
            else
                std::cout << best_obj << "\n";

            const double opt_obj_known = (double)graph.get_opt_obj();
            double gap_abs = -1.0, gap_pct_vs_opt = -1.0;
            if (best_obj != std::numeric_limits<double>::max() && opt_obj_known > 0.0) {
                gap_abs        = best_obj - opt_obj_known;
                gap_pct_vs_opt = 100.0 * gap_abs / opt_obj_known;
            }
            bool   has_solution = (best_obj != std::numeric_limits<double>::max());
            double mip_gap_pct  = solver.get_mip_gap() == std::numeric_limits<double>::max()
                                  ? -1.0 : solver.get_mip_gap() * 100.0;

            std::cout << "Opt obj (known): " << (opt_obj_known > 0 ? opt_obj_known : -1) << "\n"
                      << "Gap vs optimal : "
                      << (gap_pct_vs_opt >= 0 ? std::to_string(gap_pct_vs_opt)+"%" : "N/A") << "\n"
                      << "Solve time     : " << t_solve << "s\n"
                      << "Total time     : " << t_total << "s\n";

            { std::ofstream f(obj_csv, std::ios::app);
              f << std::fixed << std::setprecision(4)
                << fname << "," << num_edges << ","
                << reduce.get_objective_value_sampling() << ","
                << reduce.get_reduced_problem_size() << ","
                << (opt_obj_known > 0 ? opt_obj_known : -1) << ","
                << (has_solution ? best_obj : -1.0) << ","
                << gap_abs << "," << gap_pct_vs_opt << ","
                << mip_gap_pct << "," << solver.get_bb_nodes() << ","
                << (!has_solution ? "none" : solver.get_is_optimal() ? "optimal" : "feasible")
                << "\n"; }
            { std::ofstream f(time_csv, std::ios::app);
              f << std::fixed << std::setprecision(6)
                << fname << "," << (w1-w0) << "," << (w2-w1) << ","
                << (w3-w2) << "," << t_solve << "," << t_total << "\n"; }
            { std::ofstream f(metrics_csv, std::ios::app);
              f << std::fixed << std::setprecision(6)
                << fname << "," << m.TP << "," << m.FP << "," << m.TN << "," << m.FN << ","
                << m.accuracy() << "," << m.precision() << "," << m.recall() << "," << m.f1() << "\n"; }

            agg.add(m, w1-w0, w2-w1, w3-w2, t_solve, t_total,
                    gap_pct_vs_opt, solver.get_is_optimal(), has_solution);

        } catch (const std::exception& e) {
            std::cerr << "  [SKIP] " << fname << ": " << e.what() << "\n"; ++skipped;
        } catch (...) {
            std::cerr << "  [SKIP] " << fname << ": unknown error\n"; ++skipped;
        }
    }

    if (skipped > 0)
        std::cout << "\n  Skipped " << skipped << " file(s) (missing or unreadable).\n";
    print_agg(agg, test_instance);

    std::ofstream f(OUTPUT_DIR + tag + "_summary.csv", std::ios::trunc);
    if (!f) { std::cerr << "Cannot open summary CSV for " << tag << "\n"; return; }
    f << std::fixed << std::setprecision(6)
      << "metric,macro,micro\n"
      << "accuracy,"  << agg.macro_accuracy()  << "," << agg.micro_accuracy()  << "\n"
      << "precision," << agg.macro_precision() << "," << agg.micro_precision() << "\n"
      << "recall,"    << agg.macro_recall()    << "," << agg.micro_recall()    << "\n"
      << "F1,"        << agg.macro_f1()        << "," << agg.micro_f1()        << "\n"
      << "TP,,"       << agg.TP  << "\n" << "FP,,"  << agg.FP  << "\n"
      << "TN,,"       << agg.TN  << "\n" << "FN,,"  << agg.FN  << "\n\n"
      << "metric,value\n"
      << "files_total,"     << agg.count          << "\n"
      << "solver_optimal,"  << agg.optimal_count  << "\n"
      << "solver_feasible," << agg.feasible_count << "\n"
      << "solver_no_sol,"   << agg.no_sol_count   << "\n"
      << "gap_files,"       << agg.gap_count      << "\n"
      << "avg_gap_pct,"     << agg.avg_gap_pct()  << "\n"
      << "avg_t_read,"      << agg.avg_t_read()   << "\n"
      << "avg_t_sample,"    << agg.avg_t_sample() << "\n"
      << "avg_t_reduce,"    << agg.avg_t_reduce() << "\n"
      << "avg_t_solve,"     << agg.avg_t_solve()  << "\n"
      << "avg_t_total,"     << agg.avg_t_total()  << "\n"
      << "sum_t_total,"     << agg.sum_t_total    << "\n";
    std::cout << "\nTesting on " << test_instance << " complete.\n";
}

// =============================================================================
// Grid Search
// =============================================================================
TSP::SolverParams run_grid_search(const std::string& train_instance,
                                  int pilot_n=5, double cutoff_sec=60.0,
                                  const std::string& out_csv="")
{
    std::cout << "\n========================================\n"
              << "GRID SEARCH on instance : " << train_instance << "\n"
              << "Pilot files             : " << pilot_n        << "\n"
              << "Per-file cutoff         : " << cutoff_sec     << "s\n"
              << "========================================\n";
    std::vector<std::string> pilot;
    pilot.reserve(pilot_n);
    for (int i = 0; i < pilot_n; ++i) pilot.push_back(ToString(i, 3));
    const std::string instance_dir = INSTANCE_BASE_DIR + train_instance + "/";
    std::string csv = out_csv.empty()
                    ? OUTPUT_DIR + "grid_search_" + train_instance + ".csv" : out_csv;
    TSP::GridSearch gs(pilot, instance_dir, cutoff_sec, csv, model_name_for(train_instance));
    gs.run();
    TSP::SolverParams best = gs.best_params();
    std::cout << "\n[GridSearch] Best params: " << best.label() << "\n";
    return best;
}

// =============================================================================
// TSPLIB helpers
// =============================================================================

// Collect all base names that have BOTH <base>.tsp AND <base>.opt.tour
static std::vector<std::string>
collect_tsplib_instances(const std::string& tsplib_dir)
{
    std::vector<std::string> tsp_bases, opt_bases;
    DIR* dir = opendir(tsplib_dir.c_str());
    if (!dir) {
        std::cerr << "Cannot open TSPLIB directory: " << tsplib_dir << "\n";
        return {};
    }
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string fname(entry->d_name);
        // .tsp (but NOT .opt.tour which also ends in p)
        if (fname.size() > 4 && fname.substr(fname.size()-4) == ".tsp")
            tsp_bases.push_back(fname.substr(0, fname.size()-4));
        // .opt.tour  (9 chars)
        if (fname.size() > 9 && fname.substr(fname.size()-9) == ".opt.tour")
            opt_bases.push_back(fname.substr(0, fname.size()-9));
    }
    closedir(dir);
    std::sort(tsp_bases.begin(), tsp_bases.end());
    std::sort(opt_bases.begin(),  opt_bases.end());
    std::vector<std::string> result;
    std::set_intersection(tsp_bases.begin(), tsp_bases.end(),
                          opt_bases.begin(),  opt_bases.end(),
                          std::back_inserter(result));
    return result;
}

// Copy <tsplib_dir>/<base>.opt.tour  ->  <staging_dir>/<base>.sol
// The Graph class reads <dir>/<name>.sol, so this bridges the naming gap.
static bool stage_sol_file(const std::string& tsplib_dir,
                            const std::string& staging_dir,
                            const std::string& base)
{
    std::string src = tsplib_dir  + "/" + base + ".opt.tour";
    std::string dst = staging_dir + "/" + base + ".sol";
    std::ifstream in(src, std::ios::binary);
    if (!in) { std::cerr << "Cannot open " << src << "\n"; return false; }
    std::ofstream out(dst, std::ios::binary | std::ios::trunc);
    if (!out) { std::cerr << "Cannot open " << dst << "\n"; return false; }
    out << in.rdbuf();
    return out.good();
}

// Run the full pipeline (read -> sample -> reduce -> CPLEX) for one instance.
static void run_tsplib_instance(
    const std::string&      base,
    const std::string&      staging_dir,   // contains <base>.tsp and <base>.sol
    const std::string&      model_name,
    double                  cutoff,
    const TSP::SolverParams solver_params,
    double                  threshold,
    int                     top_k,
    std::ofstream&          obj_csv,
    std::ofstream&          time_csv,
    std::ofstream&          metrics_csv,
    AggMetrics&             agg,
    int&                    skipped)
{
    using namespace TSP;
    std::cout << "\n========================================\n"
              << "TSPLIB instance: " << base << "\n"
              << "========================================\n";
    try {
        double w0 = get_wall_time();

        // Graph constructor expects <dir>/<name>.tsp and <dir>/<name>.sol
        const auto graph     = Graph(base, staging_dir + "/");
        const auto n         = graph.size();
        auto       num_edges = (std::uint64_t)n * (n - 1);
        double w1 = get_wall_time();
        std::cout << "Read time      : " << (w1-w0) << "s  n=" << n
                  << "  |E|=" << num_edges << "\n";

        auto reduce = Reduce(graph, threshold, model_name, /*skip_sampling=*/false, top_k);
        double w2 = get_wall_time();
        std::cout << "Sampling time  : " << (w2-w1) << "s  best_obj="
                  << reduce.get_objective_value_sampling() << "\n";

        reduce.removing_variables_logistic_regression();
        double w3 = get_wall_time();
        std::cout << "Reduction time : " << (w3-w2) << "s  |E_s|="
                  << reduce.get_reduced_problem_size() << "\n";

        Metrics m = compute_metrics(graph, reduce);
        print_metrics(m, "LR prediction vs opt tour");

        double elapsed = w3 - w0;
        double rc      = std::max(MIN_SOLVER_TIME, cutoff - elapsed);
        auto solver = Solver(graph, reduce, rc, solver_params);
        solver.solve_tsp_cplex();

        double best_obj = solver.get_objective_value();
        double w4 = get_wall_time();
        double t_solve = w4 - w3, t_total = w4 - w0;

        std::cout << "Solver obj     : ";
        if (best_obj == std::numeric_limits<double>::max())
            std::cout << "NO SOLUTION FOUND\n";
        else
            std::cout << std::fixed << std::setprecision(2) << best_obj << "\n";

        const double opt_obj_known = (double)graph.get_opt_obj();
        double gap_abs = -1.0, gap_pct_vs_opt = -1.0;
        if (best_obj != std::numeric_limits<double>::max() && opt_obj_known > 0.0) {
            gap_abs        = best_obj - opt_obj_known;
            gap_pct_vs_opt = 100.0 * gap_abs / opt_obj_known;
        }
        bool   has_solution = (best_obj != std::numeric_limits<double>::max());
        double mip_gap_pct  = solver.get_mip_gap() == std::numeric_limits<double>::max()
                              ? -1.0 : solver.get_mip_gap() * 100.0;

        std::cout << "Opt obj (known): " << (opt_obj_known > 0 ? opt_obj_known : -1) << "\n"
                  << "Gap vs optimal : "
                  << (gap_pct_vs_opt >= 0 ? std::to_string(gap_pct_vs_opt)+"%" : "N/A") << "\n"
                  << "Solve time     : " << t_solve << "s\n"
                  << "Total time     : " << t_total << "s\n";

        obj_csv << std::fixed << std::setprecision(4)
                << base << "," << n << "," << num_edges << ","
                << reduce.get_objective_value_sampling() << ","
                << reduce.get_reduced_problem_size() << ","
                << (opt_obj_known > 0 ? opt_obj_known : -1) << ","
                << (has_solution ? best_obj : -1.0) << ","
                << gap_abs << "," << gap_pct_vs_opt << ","
                << mip_gap_pct << "," << solver.get_bb_nodes() << ","
                << (!has_solution ? "none" : solver.get_is_optimal() ? "optimal" : "feasible")
                << "\n";

        time_csv << std::fixed << std::setprecision(6)
                 << base << "," << (w1-w0) << "," << (w2-w1) << ","
                 << (w3-w2) << "," << t_solve << "," << t_total << "\n";

        metrics_csv << std::fixed << std::setprecision(6)
                    << base << "," << m.TP << "," << m.FP << "," << m.TN << "," << m.FN << ","
                    << m.accuracy() << "," << m.precision() << "," << m.recall() << "," << m.f1()
                    << "\n";

        agg.add(m, w1-w0, w2-w1, w3-w2, t_solve, t_total,
                gap_pct_vs_opt, solver.get_is_optimal(), has_solution);

    } catch (const std::exception& e) {
        std::cerr << "  [SKIP] " << base << ": " << e.what() << "\n"; ++skipped;
    } catch (...) {
        std::cerr << "  [SKIP] " << base << ": unknown error\n"; ++skipped;
    }
}

// =============================================================================
// TSPLIB top-level runner
// =============================================================================
void run_tsplib_testing(const std::string&             tsplib_dir,
                        const std::string&             model_name,
                        double                         cutoff,
                        const TSP::SolverParams        solver_params,
                        double                         threshold,
                        int                            top_k,
                        const std::string&             output_dir,
                        const std::vector<std::string>& only_instances)
{
    // 1. Discover instances
    std::vector<std::string> instances = collect_tsplib_instances(tsplib_dir);
    if (instances.empty()) {
        std::cerr << "No TSPLIB instances found (need both .tsp and .opt.tour).\n";
        return;
    }

    // Filter to requested subset (if provided)
    if (!only_instances.empty()) {
        std::vector<std::string> filtered;
        for (const auto& req : only_instances) {
            bool found = false;
            for (const auto& inst : instances)
                if (inst == req) { filtered.push_back(inst); found = true; break; }
            if (!found)
                std::cerr << "Warning: instance '" << req
                          << "' not found (no .tsp + .opt.tour pair).\n";
        }
        instances = filtered;
    }

    std::cout << "\n========================================="
              << "\nTSPLIB TESTING"
              << "\n  Directory    : " << tsplib_dir
              << "\n  Model file   : " << model_name
              << "\n  LR threshold : " << threshold
              << "\n  Top-K        : " << top_k
              << "\n  Cutoff (s)   : " << cutoff
              << "\n  Output dir   : " << output_dir
              << "\n  Instances    : " << instances.size() << "\n";
    for (const auto& inst : instances) std::cout << "    " << inst << "\n";
    std::cout << "========================================\n";

    // 2. Create staging dir — holds .tsp copies + .sol files (renamed .opt.tour)
    const std::string staging_dir = output_dir + "/tsplib_staging";
    { std::string cmd = "mkdir -p \"" + staging_dir + "\""; system(cmd.c_str()); }
    { std::string cmd = "mkdir -p \"" + output_dir  + "\""; system(cmd.c_str()); }

    // 3. Open result CSVs
    const std::string obj_csv_path     = output_dir + "/tsplib_res_obj.csv";
    const std::string time_csv_path    = output_dir + "/tsplib_res_time.csv";
    const std::string metrics_csv_path = output_dir + "/tsplib_res_metrics.csv";

    std::ofstream obj_csv(obj_csv_path, std::ios::trunc);
    std::ofstream time_csv(time_csv_path, std::ios::trunc);
    std::ofstream metrics_csv(metrics_csv_path, std::ios::trunc);
    if (!obj_csv || !time_csv || !metrics_csv) {
        std::cerr << "Cannot open output CSV files in " << output_dir << "\n"; return;
    }
    obj_csv     << "instance,n,|E|,Y_s,|E_s|,opt_obj,Y,gap_abs,gap_pct,"
                   "mip_gap_pct,bb_nodes,status\n";
    time_csv    << "instance,t_read,t_sample,t_reduce,t_solve,t_total\n";
    metrics_csv << "instance,TP,FP,TN,FN,accuracy,precision,recall,F1\n";

    // 4. Process each instance
    AggMetrics agg;
    int skipped = 0;

    for (const auto& base : instances) {
        // Copy .tsp to staging dir (skip if already there)
        {
            std::string dst = staging_dir + "/" + base + ".tsp";
            std::ifstream test_dst(dst);
            if (!test_dst) {
                std::string cmd = "cp \"" + tsplib_dir + "/" + base + ".tsp\" \"" + dst + "\"";
                if (system(cmd.c_str()) != 0) {
                    std::cerr << "[SKIP] Could not copy .tsp for " << base << "\n";
                    ++skipped; continue;
                }
            }
        }
        // Copy .opt.tour -> .sol in staging dir
        if (!stage_sol_file(tsplib_dir, staging_dir, base)) {
            std::cerr << "[SKIP] Could not stage .sol for " << base << "\n";
            ++skipped; continue;
        }

        run_tsplib_instance(base, staging_dir, model_name,
                            cutoff, solver_params, threshold, top_k,
                            obj_csv, time_csv, metrics_csv, agg, skipped);
    }

    // 5. Aggregate summary
    if (skipped > 0)
        std::cout << "\n  Skipped " << skipped << " instance(s).\n";
    print_agg(agg, "TSPLIB");

    const std::string summary_path = output_dir + "/tsplib_summary.csv";
    std::ofstream sf(summary_path, std::ios::trunc);
    if (sf) {
        sf << std::fixed << std::setprecision(6)
           << "metric,macro,micro\n"
           << "accuracy,"  << agg.macro_accuracy()  << "," << agg.micro_accuracy()  << "\n"
           << "precision," << agg.macro_precision() << "," << agg.micro_precision() << "\n"
           << "recall,"    << agg.macro_recall()    << "," << agg.micro_recall()    << "\n"
           << "F1,"        << agg.macro_f1()        << "," << agg.micro_f1()        << "\n"
           << "TP,,"       << agg.TP << "\nFP,," << agg.FP
           << "\nTN,,"     << agg.TN << "\nFN,," << agg.FN << "\n\n"
           << "metric,value\n"
           << "instances_total,"   << agg.count          << "\n"
           << "solver_optimal,"    << agg.optimal_count  << "\n"
           << "solver_feasible,"   << agg.feasible_count << "\n"
           << "solver_no_sol,"     << agg.no_sol_count   << "\n"
           << "gap_instances,"     << agg.gap_count      << "\n"
           << "avg_gap_pct,"       << agg.avg_gap_pct()  << "\n"
           << "avg_t_read,"        << agg.avg_t_read()   << "\n"
           << "avg_t_sample,"      << agg.avg_t_sample() << "\n"
           << "avg_t_reduce,"      << agg.avg_t_reduce() << "\n"
           << "avg_t_solve,"       << agg.avg_t_solve()  << "\n"
           << "avg_t_total,"       << agg.avg_t_total()  << "\n"
           << "sum_t_total,"       << agg.sum_t_total    << "\n";
        std::cout << "Summary written to : " << summary_path << "\n";
    }
    std::cout << "\nResults written to:\n"
              << "  " << obj_csv_path     << "\n"
              << "  " << time_csv_path    << "\n"
              << "  " << metrics_csv_path << "\n"
              << "  " << summary_path     << "\n";
}

// =============================================================================
// Usage
// =============================================================================
static void print_usage(const char* prog) {
    std::cerr
        << "Usage (TSPLIB mode — test a pre-trained model on TSPLIB):\n"
        << "  " << prog << " --tsplib <dir> --model <model_file> [options]\n\n"
        << "TSPLIB mode options:\n"
        << "  --tsplib <dir>          Path to TSPLIB directory (required)\n"
        << "  --model <file>          Pre-trained model file name (required)\n"
        << "  --instance <name>       Only test this instance (repeatable)\n"
        << "  --threshold <v>         LR threshold in (0,1), default 0.35\n"
        << "  --top-k <k>             Edges per node to keep, default 30 (0=disabled)\n"
        << "  --cutoff <s>            CPLEX time limit in seconds, default 3000\n"
        << "  --output-dir <dir>      Results directory, default ../results/tsplib\n"
        << "\n"
        << "Usage (MATILDA mode — original workflow):\n"
        << "  " << prog << " <train_instance> [options]\n"
        << "  " << prog << " --train-instance <name|idx> [options]\n\n"
        << "MATILDA train_instance: index 0-"
        << (int)ALL_INSTANCES.size()-1 << " or name:\n";
    for (int i = 0; i < (int)ALL_INSTANCES.size(); ++i)
        std::cerr << "  " << i << "  " << ALL_INSTANCES[i] << "\n";
    std::cerr
        << "\nMATILDA options:\n"
        << "  --train-instance <n>    Instance to train on\n"
        << "  --test-only             Skip training, reuse saved model\n"
        << "  --threshold <v>         LR threshold in (0,1)\n"
        << "  --top-k <k>             Edges per node to keep\n"
        << "  --cutoff <s>            CPLEX time limit\n"
        << "  --test-instance <n>     Test on this instance (repeatable)\n"
        << "  --leave-one-out         Test on all instances except training one\n"
        << "  --grid-search [N [T]]   CPLEX grid search\n";
}

// =============================================================================
// main
// =============================================================================
int main(int argc, char* argv[]) {
    if (argc < 2) { print_usage(argv[0]); return 1; }

    // Detect TSPLIB mode early
    bool tsplib_mode = false;
    for (int a = 1; a < argc; ++a)
        if (std::string(argv[a]) == "--tsplib") { tsplib_mode = true; break; }

    // =========================================================================
    // TSPLIB MODE
    // =========================================================================
    if (tsplib_mode) {
        std::string tsplib_dir, model_name;
        double threshold = 0.35, cutoff = 3000.0;
        int    top_k     = 30;
        std::string out_dir = "../results/tsplib";
        std::vector<std::string> only_instances;

        for (int a = 1; a < argc; ++a) {
            std::string arg(argv[a]);
            if (arg == "--tsplib") {
                if (a+1 >= argc) { std::cerr << "--tsplib requires a path\n"; return 1; }
                tsplib_dir = argv[++a];
            } else if (arg == "--model") {
                if (a+1 >= argc) { std::cerr << "--model requires a file name\n"; return 1; }
                model_name = argv[++a];
            } else if (arg == "--threshold") {
                if (a+1 >= argc || sscanf(argv[++a], "%lf", &threshold) != 1
                    || threshold <= 0.0 || threshold >= 1.0) {
                    std::cerr << "--threshold must be in (0,1)\n"; return 1;
                }
            } else if (arg == "--top-k") {
                int kv;
                if (a+1 >= argc || sscanf(argv[++a], "%d", &kv) != 1 || kv < 0) {
                    std::cerr << "--top-k must be a non-negative integer\n"; return 1;
                }
                top_k = kv;
            } else if (arg == "--cutoff") {
                if (a+1 >= argc || sscanf(argv[++a], "%lf", &cutoff) != 1 || cutoff <= 0) {
                    std::cerr << "--cutoff must be positive\n"; return 1;
                }
            } else if (arg == "--output-dir") {
                if (a+1 >= argc) { std::cerr << "--output-dir requires a path\n"; return 1; }
                out_dir = argv[++a];
            } else if (arg == "--instance") {
                if (a+1 >= argc) { std::cerr << "--instance requires a name\n"; return 1; }
                only_instances.push_back(argv[++a]);
            } else {
                std::cerr << "Unknown argument in TSPLIB mode: " << arg << "\n";
                print_usage(argv[0]); return 1;
            }
        }

        if (tsplib_dir.empty()) {
            std::cerr << "Error: --tsplib <dir> is required.\n"; return 1;
        }
        if (model_name.empty()) {
            std::cerr << "Error: --model <file> is required.\n"
                      << "       Provide the pre-trained model file name.\n"; return 1;
        }

        std::cout << "\n========================================="
                  << "\nTSPLIB Mode Configuration"
                  << "\n  TSPLIB dir   : " << tsplib_dir
                  << "\n  Model file   : " << model_name
                  << "\n  LR threshold : " << threshold
                  << "\n  Top-K        : " << top_k
                  << "\n  Cutoff (s)   : " << cutoff
                  << "\n  Output dir   : " << out_dir;
        if (!only_instances.empty()) {
            std::cout << "\n  Only         :";
            for (const auto& i : only_instances) std::cout << " " << i;
        }
        std::cout << "\n========================================\n";

        TSP::SolverParams params;
        run_tsplib_testing(tsplib_dir, model_name, cutoff, params,
                           threshold, top_k, out_dir, only_instances);
        std::cout << "\nAll done.\n";
        return 0;
    }

    // =========================================================================
    // MATILDA MODE (original, unchanged)
    // =========================================================================
    std::string train_instance;
    bool   test_only = false, leave_one_out = false;
    double threshold = 0.8, cutoff = 3000.0;
    int    top_k = 30;
    bool   do_grid_search = false;
    int    gs_pilot_n = 5;
    double gs_cutoff_sec = 60.0;
    std::vector<std::string> test_instances;

    for (int a = 1; a < argc; ++a) {
        std::string arg(argv[a]);
        if (arg == "--train-instance") {
            if (a+1 >= argc) { std::cerr << "--train-instance requires a value\n"; return 1; }
            std::string val = argv[++a];
            int idx;
            if (sscanf(val.c_str(), "%d", &idx) == 1) {
                if (idx < 0 || idx >= (int)ALL_INSTANCES.size()) {
                    std::cerr << "--train-instance index out of range\n"; return 1;
                }
                train_instance = ALL_INSTANCES[idx];
            } else {
                if (!is_valid_instance(val)) {
                    std::cerr << "--train-instance: unknown \"" << val << "\"\n";
                    print_usage(argv[0]); return 1;
                }
                train_instance = val;
            }
        } else if (arg == "--test-only")     { test_only = true;
        } else if (arg == "--leave-one-out") { leave_one_out = true;
        } else if (arg == "--threshold") {
            if (a+1 >= argc || sscanf(argv[++a], "%lf", &threshold) != 1
                || threshold <= 0.0 || threshold >= 1.0) {
                std::cerr << "--threshold must be in (0, 1)\n"; return 1;
            }
        } else if (arg == "--top-k") {
            int kv;
            if (a+1 >= argc || sscanf(argv[++a], "%d", &kv) != 1 || kv < 0) {
                std::cerr << "--top-k must be non-negative integer\n"; return 1;
            }
            top_k = kv;
        } else if (arg == "--cutoff") {
            if (a+1 >= argc || sscanf(argv[++a], "%lf", &cutoff) != 1 || cutoff <= 0) {
                std::cerr << "--cutoff must be positive\n"; return 1;
            }
        } else if (arg == "--test-instance") {
            if (a+1 >= argc) { std::cerr << "--test-instance requires a value\n"; return 1; }
            std::string ti = argv[++a];
            if (!is_valid_instance(ti)) {
                std::cerr << "--test-instance: unknown \"" << ti << "\"\n"; return 1;
            }
            test_instances.push_back(ti);
        } else if (arg == "--grid-search") {
            do_grid_search = true;
            if (a+1 < argc && argv[a+1][0] != '-') {
                int iv; if (sscanf(argv[a+1], "%d", &iv) == 1) { gs_pilot_n = iv; ++a; }
            }
            if (a+1 < argc && argv[a+1][0] != '-') {
                double dv; if (sscanf(argv[a+1], "%lf", &dv) == 1) { gs_cutoff_sec = dv; ++a; }
            }
        } else if (train_instance.empty()) {
            int idx;
            if (sscanf(arg.c_str(), "%d", &idx) == 1) {
                if (idx < 0 || idx >= (int)ALL_INSTANCES.size()) {
                    std::cerr << "Index out of range\n"; return 1;
                }
                train_instance = ALL_INSTANCES[idx];
            } else {
                if (!is_valid_instance(arg)) {
                    std::cerr << "Unknown instance name: " << arg << "\n";
                    print_usage(argv[0]); return 1;
                }
                train_instance = arg;
            }
        } else {
            std::cerr << "Unexpected argument: " << arg << "\n";
            print_usage(argv[0]); return 1;
        }
    }

    if (train_instance.empty()) {
        std::cerr << "Error: no training instance specified.\n";
        print_usage(argv[0]); return 1;
    }
    if (leave_one_out && !test_instances.empty()) {
        std::cerr << "Error: --leave-one-out and --test-instance cannot be used together.\n";
        return 1;
    }
    if (leave_one_out) {
        for (const auto& inst : ALL_INSTANCES)
            if (inst != train_instance) test_instances.push_back(inst);
    } else if (test_instances.empty()) {
        test_instances = ALL_INSTANCES;
    }

    std::cout << "\n========================================="
              << "\nMATILDA Configuration"
              << "\n  Train instance : " << train_instance
              << "\n  Test instances : ";
    for (const auto& ti : test_instances) std::cout << ti << " ";
    std::cout << "\n  Leave-one-out  : " << (leave_one_out ? "yes" : "no")
              << "\n  Test-only      : " << (test_only     ? "yes" : "no")
              << "\n  LR threshold   : " << threshold
              << "\n  Top-K          : " << top_k
              << "\n  Cutoff (s)     : " << cutoff
              << "\n  Grid search    : " << (do_grid_search ? "yes" : "no");
    if (do_grid_search)
        std::cout << " (pilot=" << gs_pilot_n << " cutoff=" << gs_cutoff_sec << "s)";
    std::cout << "\n  File split     :"
              << "\n    Train  : 000.." << ToString(TRAIN_FILES-1,3) << " (" << TRAIN_FILES << ")"
              << "\n    Self-test  : " << ToString(TRAIN_FILES,3) << "..189 (" << TRAIN_TEST_FILES << ")"
              << "\n    Cross-test : all 190 per instance"
              << "\n========================================\n";

    if (!test_only)
        run_training(train_instance);
    else
        std::cout << "\n[--test-only] Loading model: " << model_name_for(train_instance) << "\n";

    TSP::SolverParams best_params;
    if (do_grid_search)
        std::cout << "[--grid-search] disabled — using default CPLEX params.\n";

    const std::string mname = model_name_for(train_instance);
    for (const auto& inst : test_instances)
        run_testing(inst, train_instance, cutoff, best_params, threshold, mname, top_k);

    std::cout << "\nAll done.\n";
    return 0;
}
