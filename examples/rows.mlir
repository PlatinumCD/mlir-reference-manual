#CSR = #sparse_tensor.encoding<{
  map = (row, col) -> (row : dense, col : compressed)
}>

func.func @stored_sum(%a: tensor<3x4xf64, #CSR>) -> f64 {
  %zero = arith.constant 0.0 : f64
  %total = sparse_tensor.foreach in %a init(%zero)
      : tensor<3x4xf64, #CSR>, f64 -> f64 do {
  ^bb0(%row: index, %col: index, %v: f64, %acc: f64):
    %next = arith.addf %acc, %v : f64
    sparse_tensor.yield %next : f64
  }
  return %total : f64
}
