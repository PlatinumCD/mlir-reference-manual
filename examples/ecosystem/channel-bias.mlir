func.func @bias(%x: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2x3xf32> {
  %rows = stablehlo.broadcast_in_dim %b, dims = [1] :
      (tensor<3xf32>) -> tensor<2x3xf32>
  %sum = stablehlo.add %x, %rows : tensor<2x3xf32>
  return %sum : tensor<2x3xf32>
}
