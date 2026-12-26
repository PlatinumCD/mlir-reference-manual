util.global private @offsets = dense<[10.0, 20.0, 30.0]> : tensor<3xf32>

func.func @adjust(%x: tensor<3xf32>) -> tensor<3xf32> {
  %b = util.global.load @offsets : tensor<3xf32>
  %r = arith.addf %x, %b : tensor<3xf32>
  return %r : tensor<3xf32>
}
