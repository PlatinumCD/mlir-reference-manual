func.func @product(%a: tensor<128x64xf32>, %b: tensor<64x96xf32>) -> tensor<128x96xf32> {
  %z = arith.constant 0.0 : f32
  %t = tensor.empty() : tensor<128x96xf32>
  %acc = linalg.fill ins(%z : f32) outs(%t : tensor<128x96xf32>) -> tensor<128x96xf32>
  %p = linalg.matmul ins(%a, %b : tensor<128x64xf32>, tensor<64x96xf32>)
      outs(%acc : tensor<128x96xf32>) -> tensor<128x96xf32>
  return %p : tensor<128x96xf32>
}
