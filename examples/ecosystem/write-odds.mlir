func.func @main() -> i32 {
  %base = arith.constant dense<[10,11,12,13,14,15,16,17]> : tensor<8xi32>
  %data = ndarray.copy %base : tensor<8xi32> -> tensor<8xi32>
  %src = arith.constant dense<[20,21,22,23]> : tensor<4xi32>
  %updated = ndarray.insert_slice %src into %data[1][4][2]
      : tensor<4xi32> into tensor<8xi32>
  %c5 = arith.constant 5 : index
  %r = tensor.extract %updated[%c5] : tensor<8xi32>
  return %r : i32
}
