cmake_minimum_required(VERSION 3.20)
project(ManualOpt LANGUAGES C CXX)
find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(AddLLVM)

add_executable(manual-opt manual-opt.cpp)
target_compile_features(manual-opt PRIVATE cxx_std_17)
target_include_directories(manual-opt SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})
llvm_update_compile_flags(manual-opt)
target_link_libraries(manual-opt PRIVATE
  MLIRArithDialect MLIRFuncDialect MLIROptLib MLIRTransforms)
