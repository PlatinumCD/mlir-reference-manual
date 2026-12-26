func.func @every_other(%samples: tensor<16xf32>) -> tensor<3xf32> {
  %mid = tensor.extract_slice %samples[2][7][2]
      : tensor<16xf32> to tensor<7xf32>
  %part = tensor.extract_slice %mid[1][3][2]
      : tensor<7xf32> to tensor<3xf32>
  return %part : tensor<3xf32>
}
