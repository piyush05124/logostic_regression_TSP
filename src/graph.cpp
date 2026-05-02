#include "graph.h"
#include <stdexcept>
#include <cmath>
#include <limits>
#include <random>
#include <iterator>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

namespace TSP {
    Graph::Graph(std::string file_name, std::string input_dir) : file_name{file_name}, input_dir{input_dir} {
        read_graph();
        // FIX-G2: initialise optimal_solution to all-false so get_optimal_value(i,j)
        // is safe even when no .sol file exists. read_optimal_solution() overwrites
        // this only for the arcs that appear in the known tour.
        optimal_solution.assign(n_nodes, std::vector<bool>(n_nodes, false));
        read_optimal_solution();
        compute_alpha_nearness();
    }

    void Graph::read_optimal_solution(){
        std::string opt_file_name = input_dir + file_name + ".sol";
        std::ifstream opt_file(opt_file_name);
        if (!opt_file){
            std::cout << "optimal solution is not provided \n";
            return;
        }
        std::string line;
        bool READ_Point = 0;
        std::uint32_t node;
        opt_obj = 0;       // reset before accumulating
        opt_tour.clear();  // B1 FIX: clear BEFORE the read loop, not after
        while(getline(opt_file, line)) {
            // Strip Windows \r and trim whitespace — CRLF files have
            // "TOUR_SECTION\r" which never matched "TOUR_SECTION"
            if (!line.empty() && line.back() == '\r') line.pop_back();
            line = trim(line);

            if (line == "EOF" || line == "-1") {
                break;
            }
            if (READ_Point){
                std::stringstream stream(line);
                while (stream >> node) {
                    opt_tour.push_back(node - 1);
                }
            }
            if (line == "TOUR_SECTION"){
                READ_Point = 1;
            }
        }
        // B2 FIX: validate tour length before indexing costs[]
        if ((std::uint32_t)opt_tour.size() != n_nodes) {
            std::cerr << "Warning: .sol tour length " << opt_tour.size()
                      << " != n_nodes " << n_nodes << " in " << input_dir+file_name << ".sol\n";
            return;
        }
        for (auto i = 0u; i < n_nodes - 1; ++i){
            opt_obj += costs[opt_tour[i]][opt_tour[i+1]];
            optimal_solution[opt_tour[i]][opt_tour[i+1]] = 1;
            optimal_solution[opt_tour[i+1]][opt_tour[i]] = 1;
        }
        opt_obj += costs[opt_tour[n_nodes-1]][opt_tour[0]];
        optimal_solution[opt_tour[n_nodes-1]][opt_tour[0]] = 1;
        optimal_solution[opt_tour[0]][opt_tour[n_nodes-1]] = 1;
        std::cout << "optimal objective value is " << opt_obj << "\n";
    }

    void Graph::read_graph(){
        std::string input_file = input_dir + file_name + ".tsp";
        std::ifstream file(input_file);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open input file: " + input_file);
        }


        std::string line;
        bool COORD = 0, isMatrix = 0, successRead = 1;
        char delimiter = ':';
        std::vector<double> x_coord, y_coord;
        std::uint32_t node, count = 0;
        double xc, yc, dis;
        std::vector<double> inp_dis;

        while(getline(file, line)) {
            // B3 FIX: use getline as loop condition
            // Strip Windows \r so keyword comparisons work on CRLF files
            if (!line.empty() && line.back() == '\r') line.pop_back();
            line = trim(line);

            if (line == "EOF" || line == "DISPLAY_DATA_SECTION") {
                break;
            }
            if (line.find(delimiter) != std::string::npos) {
                std::string keyword = line.substr(0, line.find(delimiter));
                std::string value = line.substr(line.find(delimiter) + 1, line.npos);
                if (!checkKeyword(trim(keyword), trim(value))) {
                    successRead = 0;
                    break;
                }
            }
            // Detect section headers FIRST so that the header line itself
            // is never fed into the coordinate/matrix data readers below.
            if (line == "NODE_COORD_SECTION"){
                COORD = 1;
                continue;   // header line contains no data
            }
            if (line == "EDGE_WEIGHT_SECTION") {
                isMatrix = 1;
                continue;   // header line contains no data
            }
            if (COORD){
                std::stringstream stream(line);
                stream >> node >> xc >> yc;
                x_coord.push_back(xc);
                y_coord.push_back(yc);
                count++;
            }
            if (isMatrix){
                std::stringstream stream(line);
                while (stream >> dis) {
                    inp_dis.push_back(dis);
                }
            }
        }

        if (!successRead) {
            throw std::runtime_error("Failed to parse .tsp file: " + input_file);
        }
        // B5 FIX: detect files with no coordinate or matrix section
        if (!COORD && !isMatrix) {
            throw std::runtime_error("No NODE_COORD_SECTION or EDGE_WEIGHT_SECTION in: " + input_file);
        }

        if (n_nodes == 0) {
            throw std::runtime_error("n_nodes is 0 — missing DIMENSION in: " + input_file);
        }


        costs = std::vector<std::vector<double>>(n_nodes,
                    std::vector<double>(n_nodes,
                        std::numeric_limits<double>::max()));
        if (COORD){
            if(edgeWeightType == "EUC_2D"){
                for(auto i = 0u; i < n_nodes; ++i) {
                    for(auto j = i+1; j < n_nodes; ++j) {
                        costs[i][j] = round(std::sqrt(std::pow(x_coord[i] - x_coord[j], 2.0) + std::pow(y_coord[i] - y_coord[j], 2.0)));
                        costs[j][i] = costs[i][j];
                    }
                }
            }
            else if(edgeWeightType == "GEO"){
                for (auto i = 0u; i < n_nodes; ++i){
                    x_coord[i] = 3.141592*((int)x_coord[i] + 5.0*(x_coord[i]-(int)x_coord[i])/3.0) / 180.0;
                    y_coord[i] = 3.141592*((int)y_coord[i] + 5.0*(y_coord[i]-(int)y_coord[i])/3.0) / 180.0;
                }
                for(auto i = 0u; i < n_nodes; ++i) {
                    for(auto j = i+1; j < n_nodes; ++j) {
                        costs[i][j] = (int)(6378.388 * acos(0.5*((1.0+cos(y_coord[i]-y_coord[j]))*cos(x_coord[i]-x_coord[j])-(1.0-cos(y_coord[i]-y_coord[j]))*cos(x_coord[i]+x_coord[j]))) + 1.0);
                        costs[j][i] = costs[i][j];
                    }
                }
            }
            else if(edgeWeightType == "MAX_2D"){
                for(auto i = 0u; i < n_nodes; ++i) {
                    for(auto j = i+1; j < n_nodes; ++j) {
                        costs[i][j] = round(std::max(fabs(x_coord[i] - x_coord[j]), fabs(y_coord[i] - y_coord[j])));
                        costs[j][i] = costs[i][j];
                    }
                }
            }
            else if(edgeWeightType == "ATT"){
                for(auto i = 0u; i < n_nodes; ++i) {
                    for(auto j = i+1; j < n_nodes; ++j) {
                        costs[i][j] = ceil(sqrt((std::pow(x_coord[i] - x_coord[j], 2.0) + std::pow(y_coord[i] - y_coord[j], 2.0)) / 10.0));
                        costs[j][i] = costs[i][j];
                    }
                }
            }
            else if(edgeWeightType == "CEIL_2D"){
                for(auto i = 0u; i < n_nodes; ++i) {
                    for(auto j = i+1; j < n_nodes; ++j) {
                        costs[i][j] = ceil(std::sqrt(std::pow(x_coord[i] - x_coord[j], 2.0) + std::pow(y_coord[i] - y_coord[j], 2.0)));
                        costs[j][i] = costs[i][j];
                    }
                }
            }
            else {
                throw std::runtime_error("Unknown EdgeWeightType: " + edgeWeightType);
            }
        }
        if (isMatrix){
            if (edgeWeightFormat == "FULL_MATRIX") {
                for (auto i = 0u; i < n_nodes; ++i) {
                    for (auto j = 0u; j < n_nodes; ++j) {
                        if (i != j) {
                            costs[i][j] = inp_dis[i * n_nodes + j];
                        }
                    }
                }
            }
            if ((edgeWeightFormat == "UPPER_ROW") or (edgeWeightFormat == "LOWER_COL")) {
                std::uint32_t count = 0;
                for (auto i = 0u; i < n_nodes - 1; ++i) {
                    for (auto j = i + 1; j < n_nodes; ++j) {
                        costs[i][j] = inp_dis[count];
                        costs[j][i] = inp_dis[count];
                        count++;
                    }
                }
            }
            if ((edgeWeightFormat == "LOWER_ROW") or (edgeWeightFormat == "UPPER_COL")) {
                std::uint32_t count = 0;
                for (auto i = 1u; i < n_nodes; ++i) {
                    for (auto j = 0u; j < i; ++j) {
                        costs[i][j] = inp_dis[count];
                        costs[j][i] = inp_dis[count];
                        count++;
                    }
                }
            }
            if ((edgeWeightFormat == "UPPER_DIAG_ROW") or (edgeWeightFormat == "LOWER_DIAG_COL")) {
                std::uint32_t count = 0;
                for (auto i = 0u; i < n_nodes; ++i) {
                    for (auto j = i; j < n_nodes; ++j) {
                        if (i != j) {
                            costs[i][j] = inp_dis[count];
                            costs[j][i] = inp_dis[count];
                        }
                        count++;
                    }
                }
            }
            if ((edgeWeightFormat == "LOWER_DIAG_ROW") or (edgeWeightFormat == "UPPER_DIAG_COL")) {
                std::uint32_t count = 0;
                for (auto i = 0u; i < n_nodes; ++i) {
                    for (auto j = 0u; j < i + 1; ++j) {
                        if (j != i) {
                            costs[i][j] = inp_dis[count];
                            costs[j][i] = inp_dis[count];
                        }
                        count++;
                    }
                }
            }
        }

        min_costs  = std::vector<double>(n_nodes, std::numeric_limits<double>::max());
        max_costs  = std::vector<double>(n_nodes, 0.0);
        mean_costs = std::vector<double>(n_nodes, 0.0);
        for (auto i = 0u; i < n_nodes; ++i) {
            for (auto j = 0u; j < n_nodes; ++j) {
                if (i != j){
                    if (costs[i][j] < min_costs[i]){
                        min_costs[i] = costs[i][j];
                    }
                    if (costs[i][j] > max_costs[i]){
                        max_costs[i] = costs[i][j];
                    }
                    mean_costs[i] += costs[i][j];
                }
            }
            mean_costs[i] /= (n_nodes - 1);
        }
    }

    bool Graph::checkKeyword(std::string keyword, std::string value) {
        if (keyword == "NAME") {
            name = value;
        }
        else if (keyword == "TYPE") {
            if ((value == "TSP") || (value == "ATSP")) {
                type = value;
            }
            else {
                std::cout << keyword << " not supported" << std::endl;
                return 0;
            }
        }
        else if (keyword == "COMMENT") {
            comment = value;
        }
        else if (keyword == "DIMENSION") {
            n_nodes = std::stoi(value);
        }
        else if (keyword == "EDGE_WEIGHT_TYPE") {
            edgeWeightType = value;
        }
        else if (keyword == "EDGE_WEIGHT_FORMAT") {
            if ((value == "FULL_MATRIX")  ||
                    (value == "UPPER_ROW") ||
                    (value == "LOWER_ROW") ||
                    (value == "UPPER_DIAG_ROW") ||
                    (value == "LOWER_DIAG_ROW") ||
                    (value == "UPPER_COL") ||
                    (value == "LOWER_COL") ||
                    (value == "UPPER_DIAG_COL") ||
                    (value == "LOWER_DIAG_COL")) {
                edgeWeightFormat = value;
            }
            else {
                std::cout << keyword << " not supported" << std::endl;
                return 0;
            }
        }
        else if (keyword == "DISPLAY_DATA_TYPE") {
        }
        else if (keyword == "NODE_COORD_TYPE"){
        }
        else {
            // G5 FIX: silently ignore non-standard TSPLIB keywords (e.g. BEST_KNOWN,
            // CAPACITY, COMMENT variants) instead of failing the whole file.
            std::cerr << "Warning: ignoring unknown keyword: " << keyword << "\n";
            // return true so parsing continues
        }
        return true;
    }

    std::ostream& operator<<(std::ostream& out, const Graph& g) {
        for(const auto& row : g.costs) {
            std::copy(row.begin(), row.end(), std::ostream_iterator<double>(out, "\t"));
            out << "\n";
        }
        return out;
    }

    std::string Graph::trim(std::string s) {
        s.erase(std::find_if(s.rbegin(), s.rend(), [](int c){return !std::isspace(c);}).base(), s.end());
        s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](int c){return !std::isspace(c);}));
        return s;
    }

    // =========================================================================
    // compute_alpha_nearness
    // Delegates to the standalone function in alpha_nearness.h which owns
    // the full MST + bottleneck algorithm.  Graph stores the result for
    // O(1) per-edge lookup via get_alpha_nearness(i, j).
    // =========================================================================
    void Graph::compute_alpha_nearness() {
        alpha_nearness = TSP::compute_alpha_nearness(n_nodes, costs);
    }
}
