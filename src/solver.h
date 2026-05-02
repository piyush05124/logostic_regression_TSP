#ifndef SOLVER_H
#define SOLVER_H

#include "graph.h"
#include "reduce.h"
#include <iostream>
#include <limits>
#include <vector>
#include <omp.h>

// Magic tricks to have CPLEX behave well:
#ifndef IL_STD
#define IL_STD
#endif
#include <cstring>
#include <ilcplex/ilocplex.h>
ILOSTLBEGIN
// End magic tricks

namespace TSP {

// ---------------------------------------------------------------------------
// SolverParams — CPLEX parameters for TSP/MTZ.
//
// All values default to 0 (CPLEX automatic / default behaviour).
// CPLEX's built-in auto-tuning works well for small-to-medium instances.
// Override individual fields to experiment with manual tuning, or use the
// grid search to find the best combination for your instance type.
//
//   node_sel    : 0=auto, 1=best-first, 2=best-estimate
//   var_sel     : 0=auto, 3=strong-branch, 4=pseudo-cost
//   cut_*       : 0=auto, 1=moderate, 2=aggressive, -1=none
//   rins_freq   : 0=auto, n=every n B&B nodes
//   emphasis    : 0=auto/balanced, 1=feasibility, 2=optimality
//   probe       : 0=auto, 1=mild, 2=moderate, 3=aggressive
//   repair_tries: 0=auto, n=n repair attempts for MIP start
//   mip_gap     : 0.0 = use CPLEX default (1e-4 relative gap)
// ---------------------------------------------------------------------------
struct SolverParams {
    int    node_sel     = 0;    // auto
    int    var_sel      = 0;    // auto
    int    cut_cliques  = 0;    // auto
    int    cut_mir      = 0;    // auto
    int    cut_gomory   = 0;    // auto
    int    cut_flow     = 0;    // auto
    int    cut_path     = 0;    // auto
    int    rins_freq    = 0;    // auto
    int    emphasis     = 0;    // balanced (auto)
    int    probe        = 0;    // auto
    int    repair_tries = 0;    // auto
    double mip_gap      = 0.0;  // use CPLEX default (1e-4)

    std::string label() const {
        return "NS" + std::to_string(node_sel)
             + "_VS" + std::to_string(var_sel)
             + "_CL" + std::to_string(cut_cliques)
             + "_MR" + std::to_string(cut_mir)
             + "_GM" + std::to_string(cut_gomory)
             + "_FC" + std::to_string(cut_flow)
             + "_PC" + std::to_string(cut_path)
             + "_RN" + std::to_string(rins_freq)
             + "_EM" + std::to_string(emphasis)
             + "_PR" + std::to_string(probe);
    }
};

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------
class Solver {
    const Graph&  g;
    const Reduce& r;
    const double  cutoff;   // BUG-J FIX: was float in constructor param, double in member
    SolverParams  params;

    // BUG5 FIX: initialise objVal so get_objective_value() never returns
    // garbage when CPLEX fails to find any solution.
    double objVal    = std::numeric_limits<double>::max();
    double mip_gap   = std::numeric_limits<double>::max();
    long   bb_nodes  = 0;
    bool   is_optimal = false;

    std::vector<std::uint32_t> opt_sol;

    void print_solution(const IloCplex& cplex,
                        const IloArray<IloNumVarArray>& x);

  public:
    // BUG-J FIX: constructor cutoff parameter changed from float to double.
    // Previously the parameter was float but the member was double, causing a
    // silent narrowing conversion on every call.
    explicit Solver(const Graph& g, const Reduce& r, double cutoff,
                    const SolverParams& p = SolverParams{})
        : g{g}, r{r}, cutoff{cutoff}, params{p} {}

    void solve_tsp_cplex();

    double get_objective_value() const { return objVal; }
    double get_mip_gap()         const { return mip_gap; }
    long   get_bb_nodes()        const { return bb_nodes; }
    bool   get_is_optimal()      const { return is_optimal; }
    std::vector<std::uint32_t> get_optimal_solution() const { return opt_sol; }
};

} // namespace TSP

#endif
