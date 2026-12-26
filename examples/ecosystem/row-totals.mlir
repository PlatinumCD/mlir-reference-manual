func.func @row_totals(%x: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<2xf32> {
  %rows = stablehlo.broadcast_in_dim %b, dims = [1] :
      (tensor<3xf32>) -> tensor<2x3xf32>
  %sum = stablehlo.add %x, %rows : tensor<2x3xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %r = stablehlo.reduce(%sum init: %zero) applies stablehlo.add
      across dimensions = [1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}
