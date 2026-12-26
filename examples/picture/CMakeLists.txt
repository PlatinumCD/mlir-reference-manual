cmake_minimum_required(VERSION 3.31)
project(Picture LANGUAGES C CXX)
find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories("${CMAKE_CURRENT_BINARY_DIR}")
add_definitions(${LLVM_DEFINITIONS})

add_mlir_dialect(PictureOps picture)
add_executable(picture-opt picture-opt.cpp)
add_dependencies(picture-opt MLIRPictureOpsIncGen)
target_compile_features(picture-opt PRIVATE cxx_std_17)
llvm_update_compile_flags(picture-opt)
target_link_libraries(picture-opt PRIVATE
  MLIRArithDialect MLIRFuncDialect MLIROptLib MLIRTransforms)
