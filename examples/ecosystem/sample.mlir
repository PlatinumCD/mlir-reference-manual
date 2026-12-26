func.func @sample(%a: tensor<6x8xf32>) -> tensor<2x3xf32> {
  %r = tensor.extract_slice %a[1, 2][2, 3][2, 2] :
      tensor<6x8xf32> to tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}
