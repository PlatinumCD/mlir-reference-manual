func.func @compare(%actual: tensor<2xf32>) {
  check.expect_almost_eq_const(%actual, dense<[0.0, 100.0]> : tensor<2xf32>,
      atol 1.0e-4, rtol 1.0e-3) : tensor<2xf32>
  return
}
