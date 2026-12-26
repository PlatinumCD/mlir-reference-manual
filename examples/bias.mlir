func.func @bias(%batch: tensor<2x3xf32>, %offset: tensor<1x3xf32>)
    -> tensor<2x3xf32> {
  %out = tosa.add %batch, %offset
      : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}
