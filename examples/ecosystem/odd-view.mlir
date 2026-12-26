func.func @odd(%data: tensor<8xi32>) -> tensor<4xi32> {
  %view = ndarray.subview %data[1][4][2]
      : tensor<8xi32> to tensor<4xi32>
  return %view : tensor<4xi32>
}
