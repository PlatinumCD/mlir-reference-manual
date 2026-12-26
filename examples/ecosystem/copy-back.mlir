func.func @roundtrip(%in: memref<3x7xf32>, %scratch: memref<3x7xf32>,
                      %out: memref<3x7xf32>) attributes {llvm.emit_c_interface} {
  gpu.memcpy %scratch, %in : memref<3x7xf32>, memref<3x7xf32>
  gpu.memcpy %out, %scratch : memref<3x7xf32>, memref<3x7xf32>
  return
}
