func.func @row0(%a: i64, %b: i64, %c: i64, %d: i64) -> tensor<?x?xi64> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %local = tensor.from_elements %a, %b, %c, %d : tensor<2x2xi64>
  %ready, %row = distruntime.copy_permute team 22 : i64 %local
      g_shape %c4, %c2 l_offs %c0, %c0
      to n_offs %c0, %c0 n_shape %c1, %c4 axes [1, 0]
      : (tensor<2x2xi64>, index, index, index, index,
         index, index, index, index)
      -> (!distruntime.asynchandle, tensor<?x?xi64>)
  "distruntime.wait"(%ready) : (!distruntime.asynchandle) -> ()
  return %row : tensor<?x?xi64>
}
