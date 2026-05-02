#ifndef GRID_SEARCH_H
#define GRID_SEARCH_H

#include "solver.h"
#include <string>
#include <vector>

namespace TSP {

// ---------------------------------------------------------------------------
// GridSearchResult — per-combination aggregate result
// ---------------------------------------------------------------------------
struct GridSearchResult {
    SolverParams params;

    // Aggregated over all pilot files
    int    n_files        = 0;
    int    n_feasible     = 0;    // files where CPLEX found ≥1 feasible solution
    int    n_optimal      = 0;    // files where CPLEX proved optimality
    double mean_gap_pct   = 0.0;  // mean relative MIP gap (%) over feasible files
    double mean_bb_nodes  = 0.0;  // mean B&B nodes over all files
    double mean_solve_sec = 0.0;  // mean wall-clock solver time over all files

    // Composite score: lower is better.
    // score = mean_gap_pct  (infeasible files contribute gap=100%)
    //       + 0.01 * mean_bb_nodes_normalized  (tiebreak on search effort)
    double score          = 1e18;
};

// ---------------------------------------------------------------------------
// GridSearch
//
// Runs a full Cartesian-product grid over a fixed set of CPLEX parameter
// values on a small pilot set of instances, then reports the ranked results.
//
// Usage:
//   GridSearch gs(pilot_files, instance_dir, cutoff_per_file, output_csv);
//   gs.run();
//   SolverParams best = gs.best_params();
// ---------------------------------------------------------------------------
class GridSearch {
public:
    // pilot_files  : e.g. {"000","001","002","003","004"}
    // instance_dir : e.g. "../TSP_MATILDA/LKCChard/"
    // cutoff_sec   : per-file time limit handed to CPLEX (seconds)
    // out_csv      : path to write ranked results CSV (may be "")
    // model_name: filename (no dir) of the LR model to load for reduction.
    // Should be "train_model_<instance>" to match the instance being searched.
    GridSearch(const std::vector<std::string>& pilot_files,
               const std::string&              instance_dir,
               double                          cutoff_sec,
               const std::string&              out_csv    = "",
               const std::string&              model_name = "train_model");

    // Run all combinations and populate results_
    void run();

    // Return the params of the best-scoring combination (lowest score)
    SolverParams best_params() const;

    // Return all results sorted best→worst
    const std::vector<GridSearchResult>& results() const { return results_; }

    // Print a summary table to stdout
    void print_summary() const;

private:
    std::vector<std::string> pilot_files_;
    std::string              instance_dir_;
    double                   cutoff_sec_;
    std::string              out_csv_;
    std::string              model_name_;   // instance-specific LR model file

    std::vector<SolverParams>     grid_;    // all combinations
    std::vector<GridSearchResult> results_; // ranked results after run()

    // Build the Cartesian product of all candidate values
    void build_grid();

    // Run one combination on all pilot files; return its aggregate result
    GridSearchResult evaluate(const SolverParams& p) const;

    // Write results_ to out_csv_
    void write_csv() const;
};

} // namespace TSP

#endif
