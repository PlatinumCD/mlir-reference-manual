func.func @replace(%old: tensor<4xi32>, %v: i32) -> tensor<4xi32> {
  %i = arith.constant 1 : index
  %new = tensor.insert %v into %old[%i] : tensor<4xi32>
  return %new : tensor<4xi32>
}

func.func @remember(%old: tensor<4xi32>, %v: i32) -> (tensor<4xi32>, i32) {
  %i = arith.constant 1 : index
  %new = tensor.insert %v into %old[%i] : tensor<4xi32>
  %saved = tensor.extract %old[%i] : tensor<4xi32>
  return %new, %saved : tensor<4xi32>, i32
}
