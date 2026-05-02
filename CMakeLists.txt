cmake_minimum_required(VERSION 3.22.1)
project(TSP)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")
# Set CPLEX root directory
set(CPLEX_ROOT "/opt/ibm/ILOG/CPLEX_Studio2211")
#/opt/ibm/ILOG/CPLEX_Studio2211

# Explicitly set CPLEX include and library directories
set(CPLEX_INCLUDE_DIRS
    "${CPLEX_ROOT}/cplex/include"
    "${CPLEX_ROOT}/concert/include"
)

set(CPLEX_LIB_DIRS
    "${CPLEX_ROOT}/cplex/lib/x86-64_linux/static_pic"
    "${CPLEX_ROOT}/concert/lib/x86-64_linux/static_pic"
)

# Find CPLEX libraries with full paths
find_library(CPLEX_LIBRARY
    NAMES cplex
    PATHS ${CPLEX_LIB_DIRS}
    NO_DEFAULT_PATH
)

find_library(CONCERT_LIBRARY
    NAMES concert
    PATHS ${CPLEX_LIB_DIRS}
    NO_DEFAULT_PATH
)

find_library(ILOCPLEX_LIBRARY
    NAMES ilocplex
    PATHS ${CPLEX_LIB_DIRS}
    NO_DEFAULT_PATH
)


find_package(Eigen3 REQUIRED)


# Print found libraries for debugging
message(STATUS "CPLEX_LIBRARY: ${CPLEX_LIBRARY}")
message(STATUS "CONCERT_LIBRARY: ${CONCERT_LIBRARY}")
message(STATUS "ILOCPLEX_LIBRARY: ${ILOCPLEX_LIBRARY}")

# Combine all CPLEX libraries
set(CPLEX_LIBRARIES ${CPLEX_LIBRARY} ${CONCERT_LIBRARY} ${ILOCPLEX_LIBRARY})

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -O3 -flto -Wall -fPIC -fopenmp")
set(CMAKE_INCLUDE_SYSTEM_FLAG_CXX "-isystem ")

# Runtime output directory (build folder)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# Source files (excluding BLAS since we'll create a separate library)
file(GLOB_RECURSE SOURCE_FILES 
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c"
)
set(SOURCE_FILES
    ${SOURCE_FILES}
    # Add all your main project C++ files here:
    src/main.cpp
    src/graph.cpp
    src/reduce.cpp
    src/solver.cpp
    src/training.cpp           # <--- CRITICAL FIX 1: Must be compiled
    src/logisticRegression.cpp # <--- CRITICAL FIX 2: Must be compiled
)
# Remove BLAS files from main source list
# file(GLOB BLAS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/linear_svm/blas/*.c")
# list(REMOVE_ITEM SOURCE_FILES ${BLAS_SOURCES})

# Create a separate library for our BLAS
# add_library(project_blas STATIC ${BLAS_SOURCES})
# target_include_directories(project_blas PRIVATE
#     "${CMAKE_CURRENT_SOURCE_DIR}/src/linear_svm/blas"
# )

# Create executable
add_executable(TSP ${SOURCE_FILES})

# Include directories
target_include_directories(TSP PRIVATE
    # "${CMAKE_CURRENT_SOURCE_DIR}/src/svm"
    # "${CMAKE_CURRENT_SOURCE_DIR}/src/linear_svm"
    # "${CMAKE_CURRENT_SOURCE_DIR}/src/linear_svm/blas"
    ${CPLEX_INCLUDE_DIRS}
)


# target_include_directories(TSP PUBLIC ${EIGEN3_INCLUDE_DIRS})
target_link_libraries(TSP PUBLIC Eigen3::Eigen)

# Link libraries in specific order:
# 1. Our BLAS library first (using target name, not -l flag)
# 2. Then CPLEX libraries
# 3. System libraries
target_link_libraries(TSP PRIVATE
    # project_blas        # Link directly to our BLAS library target
    ${CPLEX_LIBRARIES}
    dl
    pthread
    m
    -fopenmp
)

# Linker options to handle symbol resolution
target_link_options(TSP PRIVATE
    -flto
    -Wl,--no-as-needed
    -Wl,-Bsymbolic      # Prefer our symbols over CPLEX's
)

# Force the linker to use our BLAS symbols
# Instead of using LINK_FLAGS, we'll use target_link_options with whole-archive
target_link_options(TSP PRIVATE
    -Wl,--whole-archive
    -Wl,--no-whole-archive
)# $<TARGET_FILE:project_blas>