func.func @bias(%x: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<*xf32> {
  %sum = "onnx.Add"(%x, %b) :
      (tensor<2x3xf32>, tensor<3xf32>) -> tensor<*xf32>
  return %sum : tensor<*xf32>
}
