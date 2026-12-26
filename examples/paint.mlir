func.func @paint(%dst: memref<8xf32>, %v: f32) {
  %empty = tensor.empty() : tensor<8xf32>
  %painted = linalg.fill ins(%v : f32) outs(%empty : tensor<8xf32>) -> tensor<8xf32>
  bufferization.materialize_in_destination %painted in restrict writable %dst
      : (tensor<8xf32>, memref<8xf32>) -> ()
  return
}
