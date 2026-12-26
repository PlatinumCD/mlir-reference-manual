func.func @positive(%x: tensor<10x10xf32>) -> tensor<*xf32> {
  %r = "onnx.Relu"(%x) : (tensor<10x10xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}
