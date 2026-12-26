func.func @update(%a: memref<2x3xf32>, %b: memref<3x2xf32>,
                  %c: memref<2x2xf32>) {
  linalg.matmul ins(%a, %b : memref<2x3xf32>, memref<3x2xf32>)
               outs(%c : memref<2x2xf32>)
  return
}
