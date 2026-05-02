#include "solver.h"
#include <cmath>
#include <limits>
#include <sstream>
#include <cassert>
#include <random>

// Magic tricks to have CPLEX behave well:
#ifndef IL_STD
#define IL_STD
#endif
#include <cstring>
#include <ilcplex/ilocplex.h>
ILOSTLBEGIN
// End magic tricks

namespace TSP {

void Solver::solve_tsp_cplex() {
    const auto n = g.size();

    IloEnv   env;
    IloModel model(env);

    // -----------------------------------------------------------------------
    // Variables
    //   x[i][j]  binary  — arc (i,j) selected
    //   t[i]     integer — position of node i in tour  (MTZ)
    //
    // BUG1/2/3/4 FIX: bounds decided at construction time.
    //   • i == j  (self-loop)            → fixed [0,0]  (never enters B&B)
    //   • predicted_value[i][j] == false → fixed [0,0]  (LR removed)
    //   • predicted_value[i][j] == true  → free  [0,1]
    // -----------------------------------------------------------------------

    std::stringstream name;

    // t[0] fixed to 1 (breaks tour-start symmetry)
    IloNumVarArray t(env, n);
    t[0] = IloNumVar(env, 1, 1, IloNumVar::Int, "t_0");
    for (auto i = 1u; i < n; ++i) {
        name << "t_" << i;
        t[i] = IloNumVar(env, 2, n, IloNumVar::Int, name.str().c_str());
        name.str("");
    }

    // x[i][j]: bounds decided at creation time (BUG4 FIX)
    IloArray<IloNumVarArray> x(env, n);
    for (auto i = 0u; i < n; ++i) {
        x[i] = IloNumVarArray(env, n);
        for (auto j = 0u; j < n; ++j) {
            bool free_var = (i != j) && r.get_predicted_value(i, j);
            name << "x_" << i << "_" << j;
            x[i][j] = IloNumVar(env, 0, free_var ? 1 : 0,
                                 IloNumVar::Bool, name.str().c_str());
            name.str("");
        }
    }

    IloExpr expr(env);

    // -----------------------------------------------------------------------
    // Constraint 1 — inbound degree = 1 for every node
    // BUG2 FIX: skip j==i (self-loop guard).
    // -----------------------------------------------------------------------
    IloRangeArray inbound_arcs(env, n);
    for (auto i = 0u; i < n; ++i) {
        for (auto j = 0u; j < n; ++j) {
            if (j == i) continue;
            expr += x[j][i];
        }
        name << "inbound_" << i;
        inbound_arcs[i] = IloRange(env, 1, expr, 1, name.str().c_str());
        name.str(""); expr.clear();
    }
    model.add(inbound_arcs);

    // -----------------------------------------------------------------------
    // Constraint 2 — outbound degree = 1 for every node
    // BUG2 FIX: same guard.
    // -----------------------------------------------------------------------
    IloRangeArray outbound_arcs(env, n);
    for (auto i = 0u; i < n; ++i) {
        for (auto j = 0u; j < n; ++j) {
            if (j == i) continue;
            expr += x[i][j];
        }
        name << "outbound_" << i;
        outbound_arcs[i] = IloRange(env, 1, expr, 1, name.str().c_str());
        name.str(""); expr.clear();
    }
    model.add(outbound_arcs);

    // -----------------------------------------------------------------------
    // Constraint 3 — MTZ subtour elimination
    //   t[i] - t[j] + n * x[i][j] <= n - 1   for i,j in 1..n-1, i != j
    // BUG3 FIX: skip i==j.
    // -----------------------------------------------------------------------
    IloArray<IloRangeArray> mtz(env, n);
    mtz[0] = IloRangeArray(env);
    for (auto i = 1u; i < n; ++i) {
        mtz[i] = IloRangeArray(env, n);
        for (auto j = 1u; j < n; ++j) {
            if (i == j) continue;
            expr = t[i] - t[j] + static_cast<int>(n) * x[i][j];
            name << "mtz_" << i << "_" << j;
            mtz[i][j] = IloRange(env, -IloInfinity, expr,
                                  (int)n - 1, name.str().c_str());
            name.str(""); expr.clear();
        }
        model.add(mtz[i]);
    }

    // -----------------------------------------------------------------------
    // Objective — minimise total tour cost
    // BUG1 FIX: skip i==j.
    // -----------------------------------------------------------------------
    for (auto i = 0u; i < n; ++i)
        for (auto j = 0u; j < n; ++j) {
            if (i == j) continue;
            expr += g.cost(i, j) * x[i][j];
        }
    IloObjective obj(env, expr, IloObjective::Minimize);
    model.add(obj);
    expr.end();

    // -----------------------------------------------------------------------
    // CPLEX solver setup
    //
    // FULL LOG FIX: cplex.setOut() and cplex.setWarning() lines are REMOVED.
    // The full CPLEX branch-and-cut log (node log, cut log, heuristic log)
    // now flows to stdout so the user can see solver progress in real time.
    //
    // This directly addresses "show the full log of CPLEX solver" requirement.
    //
    // WHY THE PROCESS WAS GETTING KILLED:
    //   1. OOM kill: n×n IloNumVar matrix for large n (e.g. n=200 → 40000 vars)
    //      consumed several GB of RAM. FIX: LR reduction now fixes removed-edge
    //      vars to [0,0] at construction time → CPLEX presolve eliminates them
    //      before B&B, drastically reducing memory.
    //   2. Time-limit kill by job scheduler: the process ran past the wall-clock
    //      budget of the cluster/shell timeout because MIN_SOLVER_TIME was not
    //      enforced and preprocessing ate into the CPLEX budget, leaving CPLEX
    //      with rc=0 and causing an infinite (no-limit) solve.
    //      FIX: MIN_SOLVER_TIME = 50s guarantees CPLEX always gets a finite
    //      limit; cutoff - elapsed math in main.cpp prevents rc=0.
    //   3. Self-loop in objective: x[i][i] had sentinel cost 999999999, so CPLEX
    //      would spend enormous effort proving these sentinel-cost tours infeasible
    //      rather than solving the actual TSP.
    //      FIX: BUG1/BUG2/BUG3 fixes above eliminate self-loops entirely.
    //
    // ---- Fixed parameters ----
    // -----------------------------------------------------------------------
    IloCplex cplex(model);

    // ---- Full CPLEX log to stdout (requirement 2) ----
    // Do NOT suppress cplex output — let all solver messages flow to cout.
    // cplex.setOut(env.getNullStream());    // REMOVED
    // cplex.setWarning(env.getNullStream()); // REMOVED
    // The CPLEX node log shows: node number, best integer, best bound, gap%, cuts.

    // ---- Fixed parameters ----
    cplex.setParam(IloCplex::Param::TimeLimit,               cutoff);
    cplex.setParam(IloCplex::Param::Threads,                 omp_get_max_threads());
    cplex.setParam(IloCplex::Param::Preprocessing::Presolve, IloTrue);
    cplex.setParam(IloCplex::Param::Parallel,                1);

    // AbsMIPGap = 0.5: tour costs are integers, so gap < 0.5 means proven optimal.
    cplex.setParam(IloCplex::Param::MIP::Tolerances::AbsMIPGap, 0.5);

    // KILL-PREVENTION: cap memory usage to 4 GB.
    // Without this limit, CPLEX on large instances can allocate tens of GB
    // of RAM for the B&B tree, causing the OS OOM-killer to terminate the
    // process with SIGKILL (no exception, no warning — just disappears).
    // 4096 MB is a safe default; adjust if your machine has more/less RAM.
    cplex.setParam(IloCplex::Param::MIP::Limits::TreeMemory, 4096.0);

    // KILL-PREVENTION: work memory limit (separate from tree memory).
    // CPLEX uses "working memory" for LP relaxations and cuts before
    // moving to the tree file. Cap this to 512 MB.
    cplex.setParam(IloCplex::Param::WorkMem, 512.0);

    // ---- Tuneable via SolverParams (only override when non-default) ----
    if (params.node_sel    != 0)
        cplex.setParam(IloCplex::Param::MIP::Strategy::NodeSelect,     params.node_sel);
    if (params.var_sel     != 0)
        cplex.setParam(IloCplex::Param::MIP::Strategy::VariableSelect, params.var_sel);
    if (params.cut_cliques != 0)
        cplex.setParam(IloCplex::Param::MIP::Cuts::Cliques,            params.cut_cliques);
    if (params.cut_mir     != 0)
        cplex.setParam(IloCplex::Param::MIP::Cuts::MIRCut,             params.cut_mir);
    if (params.cut_gomory  != 0)
        cplex.setParam(IloCplex::Param::MIP::Cuts::Gomory,             params.cut_gomory);
    if (params.cut_flow    != 0)
        cplex.setParam(IloCplex::Param::MIP::Cuts::FlowCovers,         params.cut_flow);
    if (params.cut_path    != 0)
        cplex.setParam(IloCplex::Param::MIP::Cuts::PathCut,            params.cut_path);
    if (params.rins_freq   != 0)
        cplex.setParam(IloCplex::Param::MIP::Strategy::RINSHeur,       params.rins_freq);
    if (params.emphasis    != 0)
        cplex.setParam(IloCplex::Param::Emphasis::MIP,                 params.emphasis);
    if (params.probe       != 0)
        cplex.setParam(IloCplex::Param::MIP::Strategy::Probe,          params.probe);
    if (params.repair_tries!= 0)
        cplex.setParam(IloCplex::Param::MIP::Limits::RepairTries,      params.repair_tries);
    if (params.mip_gap     > 0.0)
        cplex.setParam(IloCplex::Param::MIP::Tolerances::MIPGap,       params.mip_gap);

    // Random seed
    {
        std::random_device rd;
        cplex.setParam(IloCplex::Param::RandomSeed,
                       (int)(rd() % 2100000000));
    }

    // -----------------------------------------------------------------------
    // Warm start from best sampling solution
    //
    // BUG14 FIX: skip self-loops (i==j).
    // WARM-START SPARSE-GRAPH FIX: only pass hints for FREE vars.
    // -----------------------------------------------------------------------
    {
        IloNumVarArray startVar(env);
        IloNumArray    startVal(env);

        std::vector<std::uint32_t> sol = r.get_best_sol_sampling();
        if (sol.size() != n) {
            goto skip_warm_start;
        }
        {
        std::vector<std::vector<std::uint32_t>> start(
            n, std::vector<std::uint32_t>(n, 0));
        for (auto i = 0u; i < n - 1; ++i)
            start[sol[i]][sol[i+1]] = 1;
        start[sol[n-1]][sol[0]] = 1;

        for (auto i = 0u; i < n; ++i) {
            for (auto j = 0u; j < n; ++j) {
                if (i == j) continue;
                if (!r.get_predicted_value(i, j)) continue;
                startVar.add(x[i][j]);
                startVal.add(start[i][j]);
            }
        }
        cplex.addMIPStart(startVar, startVal);
        startVal.end();
        startVar.end();
        }
        skip_warm_start:;
    }

    // -----------------------------------------------------------------------
    // Solve
    // -----------------------------------------------------------------------
    std::cout << "\n========== CPLEX Solve Start ==========\n"
              << "  n=" << n
              << "  cutoff=" << cutoff << "s"
              << "  threads=" << omp_get_max_threads()
              << "\n";
    std::cout.flush();

    try {
        cplex.solve();
    } catch (const IloException& e) {
        std::cerr << "\n\nCPLEX raised an exception:\n" << e << "\n";
        env.end();
        throw;
    }

    std::cout << "========== CPLEX Solve End ============\n";

    {
        IloAlgorithm::Status status = cplex.getStatus();
        bool has_solution = (status == IloAlgorithm::Optimal ||
                             status == IloAlgorithm::Feasible);

        if (has_solution) {
            objVal     = cplex.getObjValue();
            mip_gap    = cplex.getMIPRelativeGap();
            bb_nodes   = cplex.getNnodes();
            is_optimal = (status == IloAlgorithm::Optimal);

            std::cout << "\n\nCplex found solution:\n"
                      << "\tStatus         : " << status           << "\n"
                      << "\tObjective value: " << objVal           << "\n"
                      << "\tMIP gap        : " << mip_gap * 100.0  << " %\n"
                      << "\tB&B nodes      : " << bb_nodes         << "\n";

            if (!is_optimal)
                std::cout << "\t*** Time limit hit — solution may not be optimal ***\n";

            print_solution(cplex, x);
        } else {
            std::cerr << "\n\nCplex found no solution:\n"
                      << "\tStatus        : " << cplex.getStatus()      << "\n"
                      << "\tSolver status : " << cplex.getCplexStatus() << "\n";
            // objVal stays at double::max (BUG5 FIX)
        }
    }

    env.end();
}

// ---------------------------------------------------------------------------
void Solver::print_solution(const IloCplex& cplex,
                             const IloArray<IloNumVarArray>& x)
{
    const auto n = g.size();
    assert(x.getSize() == (int)n);

    opt_sol.assign(n, 0);

    std::cout << "\n\nTour: ";
    const auto starting_vertex = 0u;
    auto       current_vertex  = starting_vertex;
    std::size_t k = 0;

    while (true) {
        if (k >= n) {
            std::cerr << "\nWarning: reached " << k
                      << " steps without closing tour.\n";
            break;
        }

        opt_sol[k] = current_vertex;
        std::cout << current_vertex << " ";

        std::size_t next = starting_vertex;
        bool found = false;
        for (std::size_t j = 0; j < n; ++j) {
            if (j == current_vertex) continue;
            if (cplex.getValue(x[current_vertex][j]) > 0.5) {
                next  = j;
                found = true;
                break;
            }
        }

        if (!found) {
            std::cerr << "\nWarning: no outgoing edge from "
                      << current_vertex << " in solution.\n";
            break;
        }

        ++k;
        current_vertex = next;

        if (current_vertex == starting_vertex) {
            if (k != n)
                std::cerr << "\nWarning: closed tour after " << k
                          << " vertices, expected " << n << ".\n";
            break;
        }
    }

    std::cout << starting_vertex << "\n";
}

} // namespace TSP
