#include "grid_search.h"
#include <stdexcept>
#include "graph.h"
#include "reduce.h"
#include "solver.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sys/time.h>

namespace TSP {

// ---------------------------------------------------------------------------
// Candidate values for each axis of the grid.
//
// Keep the grid small enough to be practical.  With 5 axes here the total
// number of combinations is:
//   node_sel(3) × var_sel(3) × cuts(2) × rins(2) × emphasis(3) = 108
// Each combination runs on N pilot files at cutoff_sec seconds each, so the
// total budget is  108 × N × cutoff_sec  seconds.
// For N=5, cutoff=60s  →  ~2.7 hours  (reasonable for an overnight run).
// For N=3, cutoff=30s  →  ~27 minutes (quick exploratory run).
// ---------------------------------------------------------------------------
static const std::vector<int> NODE_SEL_VALS    = {1, 2, 3};      // best-first, best-est, best-est+alt
static const std::vector<int> VAR_SEL_VALS     = {0, 3, 4};      // auto, strong-branch, pseudo-cost
static const std::vector<int> CUT_LEVEL_VALS   = {1, 2};         // moderate, aggressive (applied to all 3 cut types)
static const std::vector<int> RINS_FREQ_VALS   = {0, 100};       // CPLEX decides, every 100 nodes
static const std::vector<int> EMPHASIS_VALS    = {0, 1, 2};      // balanced, feasibility, optimality

// ---------------------------------------------------------------------------
static double wall_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

// ---------------------------------------------------------------------------
GridSearch::GridSearch(const std::vector<std::string>& pilot_files,
                       const std::string&              instance_dir,
                       double                          cutoff_sec,
                       const std::string&              out_csv,
                       const std::string&              model_name)
    : pilot_files_(pilot_files)
    , instance_dir_(instance_dir)
    , cutoff_sec_(cutoff_sec)
    , out_csv_(out_csv)
    , model_name_(model_name)
{}

// ---------------------------------------------------------------------------
void GridSearch::build_grid() {
    grid_.clear();
    for (int ns  : NODE_SEL_VALS)
    for (int vs  : VAR_SEL_VALS)
    for (int cl  : CUT_LEVEL_VALS)
    for (int rn  : RINS_FREQ_VALS)
    for (int em  : EMPHASIS_VALS) {
        SolverParams p;
        p.node_sel    = ns;
        p.var_sel     = vs;
        p.cut_cliques = cl;
        p.cut_mir     = cl;   // same level for all cut types
        p.cut_gomory  = cl;
        p.rins_freq   = rn;
        p.emphasis    = em;
        grid_.push_back(p);
    }
    std::cout << "\n[GridSearch] Grid size: " << grid_.size()
              << " combinations × " << pilot_files_.size()
              << " pilot files × " << cutoff_sec_ << "s = ~"
              << std::fixed << std::setprecision(0)
              << (grid_.size() * pilot_files_.size() * cutoff_sec_ / 3600.0)
              << "h total budget\n";
}

// ---------------------------------------------------------------------------
GridSearchResult GridSearch::evaluate(const SolverParams& p) const {
    GridSearchResult res;
    res.params  = p;
    res.n_files = (int)pilot_files_.size();

    double sum_gap     = 0.0;
    double sum_nodes   = 0.0;
    double sum_sec     = 0.0;
    int    n_feasible  = 0;

    for (const auto& fname : pilot_files_) {
        // GS1+S3 FIX: catch missing files and CPLEX exceptions per pilot file
        try {
        // Load graph
        const Graph  graph(fname, instance_dir_);

        // Sample + LR reduce
        Reduce reduce(graph, 0.3, model_name_);
        reduce.removing_variables_logistic_regression();

        // Solve with this parameter combo
        double t0 = wall_time();
        Solver solver(graph, reduce, cutoff_sec_, p);
        solver.solve_tsp_cplex();
        double elapsed = wall_time() - t0;

        sum_sec   += elapsed;
        sum_nodes += (double)solver.get_bb_nodes();

        double obj = solver.get_objective_value();
        if (obj < std::numeric_limits<double>::max()) {
            ++n_feasible;
            double gap = solver.get_mip_gap();
            if (gap > 1.0 || gap < 0.0) gap = 1.0;
            sum_gap += gap * 100.0;
            if (solver.get_is_optimal()) ++res.n_optimal;
        } else {
            sum_gap += 100.0;
        }
        } catch (const std::exception& e) {
            std::cerr << "  [GridSearch SKIP] " << fname << ": " << e.what() << "\n";
            sum_gap += 100.0;  // penalise skipped file
        } catch (...) {
            std::cerr << "  [GridSearch SKIP] " << fname << ": unknown error\n";
            sum_gap += 100.0;
        }
    }

    res.n_feasible     = n_feasible;
    res.mean_solve_sec = sum_sec   / res.n_files;
    res.mean_bb_nodes  = sum_nodes / res.n_files;

    // Mean gap including infeasible files (penalised as 100%)
    res.mean_gap_pct   = sum_gap / res.n_files;

    // Composite score: primary = mean_gap_pct (lower is better)
    // tiebreak: normalised B&B nodes (weight 0.001 so it rarely dominates)
    res.score = res.mean_gap_pct + 0.001 * (res.mean_bb_nodes / 1e4);

    return res;
}

// ---------------------------------------------------------------------------
void GridSearch::run() {
    build_grid();

    results_.clear();
    results_.reserve(grid_.size());

    std::cout << "\n[GridSearch] Starting evaluation...\n"
              << std::string(72, '-') << "\n";

    for (std::size_t i = 0; i < grid_.size(); ++i) {
        const auto& p = grid_[i];
        std::cout << "\n[" << (i+1) << "/" << grid_.size() << "] "
                  << p.label() << " ... " << std::flush;

        GridSearchResult res = evaluate(p);

        std::cout << "gap=" << std::fixed << std::setprecision(2)
                  << res.mean_gap_pct << "%"
                  << "  feas=" << res.n_feasible << "/" << res.n_files
                  << "  opt="  << res.n_optimal
                  << "  nodes=" << (long)res.mean_bb_nodes
                  << "  sec="  << std::setprecision(1) << res.mean_solve_sec
                  << "  score=" << std::setprecision(4) << res.score
                  << "\n";

        results_.push_back(res);
    }

    // Sort best → worst
    std::sort(results_.begin(), results_.end(),
              [](const GridSearchResult& a, const GridSearchResult& b){
                  return a.score < b.score;
              });

    print_summary();
    if (!out_csv_.empty()) write_csv();
}

// ---------------------------------------------------------------------------
SolverParams GridSearch::best_params() const {
    if (results_.empty()) {
        std::cerr << "[GridSearch] No results — call run() first.\n";
        return SolverParams{};
    }
    return results_.front().params;
}

// ---------------------------------------------------------------------------
void GridSearch::print_summary() const {
    std::cout << "\n" << std::string(72, '=') << "\n"
              << "[GridSearch] TOP-10 RESULTS (best → worst)\n"
              << std::string(72, '=') << "\n"
              << std::left
              << std::setw(40) << "Params"
              << std::setw(8)  << "Gap%"
              << std::setw(8)  << "Feas"
              << std::setw(8)  << "Opt"
              << std::setw(12) << "BB nodes"
              << std::setw(8)  << "Sec"
              << "Score\n"
              << std::string(72, '-') << "\n";

    int show = std::min((int)results_.size(), 10);
    for (int i = 0; i < show; ++i) {
        const auto& r = results_[i];
        std::cout << std::left  << std::setw(40) << r.params.label()
                  << std::right << std::setw(7)  << std::fixed
                  << std::setprecision(2) << r.mean_gap_pct << " "
                  << std::setw(5)  << r.n_feasible << "/" << r.n_files << "  "
                  << std::setw(3)  << r.n_optimal << "   "
                  << std::setw(10) << (long)r.mean_bb_nodes << "  "
                  << std::setw(6)  << std::setprecision(1) << r.mean_solve_sec << "  "
                  << std::setprecision(4) << r.score << "\n";
    }

    std::cout << "\n*** BEST params: " << results_.front().params.label()
              << "  (score=" << std::setprecision(4) << results_.front().score << ") ***\n";
}

// ---------------------------------------------------------------------------
void GridSearch::write_csv() const {
    std::ofstream f(out_csv_, std::ios::trunc);
    if (!f) {
        std::cerr << "[GridSearch] Cannot open CSV: " << out_csv_ << "\n";
        return;
    }
    f << "rank,params,node_sel,var_sel,cut_level,rins_freq,emphasis,"
      << "n_files,n_feasible,n_optimal,mean_gap_pct,mean_bb_nodes,"
      << "mean_solve_sec,score\n";

    for (std::size_t i = 0; i < results_.size(); ++i) {
        const auto& r = results_[i];
        f << (i+1) << ","
          << r.params.label()     << ","
          << r.params.node_sel    << ","
          << r.params.var_sel     << ","
          << r.params.cut_cliques << ","   // cut_level (same for all 3)
          << r.params.rins_freq   << ","
          << r.params.emphasis    << ","
          << r.n_files            << ","
          << r.n_feasible         << ","
          << r.n_optimal          << ","
          << std::fixed << std::setprecision(4)
          << r.mean_gap_pct       << ","
          << (long)r.mean_bb_nodes << ","
          << r.mean_solve_sec     << ","
          << r.score              << "\n";
    }

    std::cout << "[GridSearch] Results written to: " << out_csv_ << "\n";
}

} // namespace TSP
