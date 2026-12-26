func.func @main() -> tensor<2xf32> {
  %ref = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %x = stablehlo.constant dense<[0x3F800001, 0x40000001]> : tensor<2xf32>
  check.expect_close %x, %ref, max_ulp_difference = 1,
      min_ulp_difference = 1 : tensor<2xf32>, tensor<2xf32>
  check.expect_almost_eq %x, %ref, tolerance = 0.000001 : tensor<2xf32>
  return %x : tensor<2xf32>
}
