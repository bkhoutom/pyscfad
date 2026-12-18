cmake_minimum_required(VERSION 3.18)
project(pyscfad_ccsd_kernels LANGUAGES CXX)
set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

# Keep one extension and one BLAS/OpenMP runtime for CCSD and DLNO.
set(DLNO_CPP "${CMAKE_CURRENT_SOURCE_DIR}/../../dlno/cpp")
pybind11_add_module(_ccsd_kernels NO_EXTRAS
    kernels.cpp
    residual.cpp
    lambda.cpp
    solver.cpp
    integral_pullback.cpp
    "${DLNO_CPP}/domain_mp2.cpp"
    "${DLNO_CPP}/ccsd_t.cpp"
    "${DLNO_CPP}/ccsd_t_dressing.cpp"
)
target_include_directories(_ccsd_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(_ccsd_kernels PRIVATE cxx_std_17)
target_link_libraries(_ccsd_kernels PRIVATE OpenMP::OpenMP_CXX)
# BLAS is obtained through SciPy's Cython C API at import time, so this
# extension uses the same BLAS pool as SciPy, without another BLAS runtime.
install(TARGETS _ccsd_kernels LIBRARY DESTINATION pyscfad/cc)
