func.func @id() -> tensor<ui32> {
  %id = stablehlo.replica_id : tensor<ui32>
  return %id : tensor<ui32>
}
func.func @main() -> (tensor<ui32>, tensor<ui32>) {
  %a, %b = "interpreter.run_parallel"() {
    programs = [[@id], [@id]]
  } : () -> (tensor<ui32>, tensor<ui32>)
  check.expect_eq_const %a, dense<0> : tensor<ui32>
  check.expect_eq_const %b, dense<1> : tensor<ui32>
  return %a, %b : tensor<ui32>, tensor<ui32>
}
