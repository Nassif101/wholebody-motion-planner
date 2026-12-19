# The planner's dependencies: system packages, the geometry of nav2-hull-footprint, and the QP solvers built static
# from pinned releases (linked into the library only; no solver header is installed).
include(FetchContent)
include(ExternalProject)

get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(multi_config)
  message(FATAL_ERROR "The QP solvers are built for one configuration: use a single-configuration generator (Ninja or "
    "Unix Makefiles) instead of ${CMAKE_GENERATOR}")
endif()

find_package(Eigen3 REQUIRED NO_MODULE)  # no version in the call: Eigen 5's version file would refuse "3.3"
if(Eigen3_VERSION VERSION_LESS 3.3)
  message(FATAL_ERROR "Eigen 3.3 or newer is required (found ${Eigen3_VERSION})")
endif()
find_package(nlohmann_json 3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(fcl REQUIRED)
find_package(urdfdom REQUIRED)
find_package(Threads REQUIRED)

# FETCHCONTENT_SOURCE_DIR_HULL_FOOTPRINT=<a local copy> builds that copy instead.
FetchContent_Declare(hull_footprint
  URL https://github.com/Nassif101/nav2-hull-footprint/archive/92cd5320e4c661972492ffb8e309e968d181e6a9.tar.gz
  URL_HASH SHA256=fbe72c10772133d37239451731e89d4679d5023d76a936cd8b72621e072ecf0b
  SOURCE_SUBDIR hull_footprint DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(hull_footprint)

set(solvers ${CMAKE_BINARY_DIR}/solvers)
set(solver_args -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED_LIBS=OFF
  -DCMAKE_INSTALL_PREFIX=${solvers} -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER})
macro(solver_library name file includes)
  add_library(${name} STATIC IMPORTED GLOBAL)
  file(MAKE_DIRECTORY ${includes})
  set_target_properties(${name} PROPERTIES IMPORTED_LOCATION ${solvers}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}${file}${CMAKE_STATIC_LIBRARY_SUFFIX}
    INTERFACE_INCLUDE_DIRECTORIES "${includes}")
endmacro()

# OSQP 0.6.2 with its default options (long integers, double precision), as ROS 2 Jazzy's osqp_vendor builds it.
ExternalProject_Add(osqp_external
  URL https://github.com/osqp/osqp/releases/download/v0.6.2/complete_sources.tar.gz
  URL_HASH SHA256=0a7ade2fa19f13e13bc12f6ea0046ef764049023efb4997a4e72a76534f623ec
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  # OSQP 0.6.2 and its qdldl ask for CMake 3.2; CMake 4 needs this to configure them (no change to what is built)
  CMAKE_ARGS ${solver_args} -DCMAKE_INSTALL_INCLUDEDIR=include -DUNITTESTS=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  BUILD_BYPRODUCTS ${solvers}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}osqp${CMAKE_STATIC_LIBRARY_SUFFIX})
solver_library(wbp_osqp osqp ${solvers}/include/osqp)
set_property(TARGET wbp_osqp PROPERTY INTERFACE_LINK_LIBRARIES m ${CMAKE_DL_LIBS})
add_dependencies(wbp_osqp osqp_external)

# BLASFEO and HPIPM: BLASFEO's kernels per architecture; HPIPM's AVX target only where AVX code runs.
set(BLASFEO_VERSION 0.1.4.3)
set(HPIPM_VERSION 0.1.4)
option(WHOLEBODY_SOLVERS_GENERIC "Build BLASFEO and HPIPM with the GENERIC target" OFF)
if(WHOLEBODY_SOLVERS_GENERIC)
  set(blasfeo_target GENERIC)
  set(hpipm_target GENERIC)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  # X64_AUTOMATIC probes the build host's CPU (HASWELL down to GENERIC): the library is then specific to it.
  set(blasfeo_target X64_AUTOMATIC)
  include(CheckCSourceRuns)
  set(CMAKE_REQUIRED_FLAGS -mavx)
  check_c_source_runs("#include <immintrin.h>
int main(void) { __m256d a = _mm256_set1_pd(1.0); a = _mm256_add_pd(a, a); return _mm256_cvtsd_f64(a) == 2.0 ? 0 : 1; }"
    WHOLEBODY_HOST_RUNS_AVX)
  unset(CMAKE_REQUIRED_FLAGS)
  if(WHOLEBODY_HOST_RUNS_AVX)
    set(hpipm_target AVX)
  else()
    set(hpipm_target GENERIC)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(blasfeo_target ARMV8A_ARM_CORTEX_A57)
  set(hpipm_target GENERIC)  # HPIPM's own targets are AVX and GENERIC; BLASFEO carries the NEON kernels
else()
  set(blasfeo_target GENERIC)
  set(hpipm_target GENERIC)
endif()
message(STATUS "wholebody: BLASFEO ${BLASFEO_VERSION} (${blasfeo_target}), HPIPM ${HPIPM_VERSION} (${hpipm_target})")
set(solver_args_o2 ${solver_args} -DCMAKE_C_FLAGS_RELEASE=-O2)
ExternalProject_Add(blasfeo_external
  URL https://github.com/giaf/blasfeo/archive/refs/tags/${BLASFEO_VERSION}.tar.gz
  URL_HASH SHA256=92e33e00be7d2a814ecc982b23bfb86a50b71a168abb9009766801fb957e9046
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  CMAKE_ARGS ${solver_args_o2} -DTARGET=${blasfeo_target} -DBLAS_API=OFF -DBLASFEO_EXAMPLES=OFF -DBLASFEO_TESTING=OFF
    -DBLASFEO_HEADERS_INSTALLATION_DIRECTORY=include/blasfeo
  BUILD_BYPRODUCTS ${solvers}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}blasfeo${CMAKE_STATIC_LIBRARY_SUFFIX})
ExternalProject_Add(hpipm_external
  URL https://github.com/giaf/hpipm/archive/refs/tags/${HPIPM_VERSION}.tar.gz
  URL_HASH SHA256=1af1041fb6610f5bfcde3e8d8c02731dc52a937e589d65db73e28dcfa8c4cef3
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  DEPENDS blasfeo_external
  CMAKE_ARGS ${solver_args_o2} -DTARGET=${hpipm_target} -DHPIPM_TESTING=OFF -DBLASFEO_PATH=${solvers}
    -DBLASFEO_INCLUDE_DIR=${solvers}/include/blasfeo -DHPIPM_BLASFEO_LIB=Static
    -DHPIPM_HEADERS_INSTALLATION_DIRECTORY=include/hpipm
  BUILD_BYPRODUCTS ${solvers}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}hpipm${CMAKE_STATIC_LIBRARY_SUFFIX})
solver_library(wbp_blasfeo blasfeo ${solvers}/include/blasfeo)
set_property(TARGET wbp_blasfeo PROPERTY INTERFACE_LINK_LIBRARIES m)
add_dependencies(wbp_blasfeo blasfeo_external)
solver_library(wbp_hpipm hpipm ${solvers}/include/hpipm)
set_property(TARGET wbp_hpipm PROPERTY INTERFACE_LINK_LIBRARIES wbp_blasfeo)
add_dependencies(wbp_hpipm hpipm_external)

# DAQP 0.10.0 (its headers as "daqp/api.h").
ExternalProject_Add(daqp_external
  URL https://github.com/darnstrom/daqp/archive/refs/tags/v0.10.0.tar.gz
  URL_HASH SHA256=e0a928376fb2ecc6268be28e766bc876d49fa29ba732b65c339ad7ea1619bbd5
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  CMAKE_ARGS ${solver_args} -DCMAKE_INSTALL_INCLUDEDIR=include -DNATIVE_OPTIMIZATION=OFF -DPROFILING=OFF -DTEST=OFF
    -DBENCHMARK=OFF
  BUILD_BYPRODUCTS ${solvers}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}daqpstat${CMAKE_STATIC_LIBRARY_SUFFIX})
solver_library(wbp_daqp daqpstat ${solvers}/include)
set_property(TARGET wbp_daqp PROPERTY INTERFACE_LINK_LIBRARIES m)
add_dependencies(wbp_daqp daqp_external)

# The solvers' licenses go with the binaries they are linked into: name;file pairs (OSQP links SuiteSparse AMD and
# QDLDL).
ExternalProject_Get_Property(osqp_external SOURCE_DIR)
set(osqp_source ${SOURCE_DIR})
ExternalProject_Get_Property(blasfeo_external SOURCE_DIR)
set(blasfeo_source ${SOURCE_DIR})
ExternalProject_Get_Property(hpipm_external SOURCE_DIR)
set(hpipm_source ${SOURCE_DIR})
ExternalProject_Get_Property(daqp_external SOURCE_DIR)
set(WHOLEBODY_SOLVER_LICENSES
  osqp ${osqp_source}/LICENSE
  osqp_amd ${osqp_source}/lin_sys/direct/qdldl/amd/LICENSE
  osqp_qdldl ${osqp_source}/lin_sys/direct/qdldl/qdldl_sources/LICENSE
  blasfeo ${blasfeo_source}/LICENSE.txt
  hpipm ${hpipm_source}/LICENSE.txt
  daqp ${SOURCE_DIR}/LICENSE)
