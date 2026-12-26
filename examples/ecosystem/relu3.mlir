func.func @positive3(%x: tensor<3x4x5xf16, #zhigh.layout<{dataLayout = "3D"}>>)
    -> tensor<*xf16> {
  %r = "zhigh.Relu"(%x) :
      (tensor<3x4x5xf16, #zhigh.layout<{dataLayout = "3D"}>>) -> tensor<*xf16>
  return %r : tensor<*xf16>
}
