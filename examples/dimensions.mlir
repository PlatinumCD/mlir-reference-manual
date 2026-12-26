func.func @image_size(%image: tensor<?x32xf32>) -> (index, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = tensor.dim %image, %c0 : tensor<?x32xf32>
  %cols = tensor.dim %image, %c1 : tensor<?x32xf32>
  return %rows, %cols : index, index
}

func.func @after_widening(%image: tensor<24x32xf32>) -> index {
  %c0 = arith.constant 0 : index
  %wide = tensor.cast %image : tensor<24x32xf32> to tensor<?x32xf32>
  %rows = tensor.dim %wide, %c0 : tensor<?x32xf32>
  return %rows : index
}

func.func @combined_rows(%a: tensor<?x32xf32>, %b: tensor<?x32xf32>) -> index {
  %ab = tensor.concat dim(0) %a, %b
      : (tensor<?x32xf32>, tensor<?x32xf32>) -> tensor<?x32xf32>
  %zero = arith.constant 0 : index
  %n = tensor.dim %ab, %zero : tensor<?x32xf32>
  return %n : index
}
