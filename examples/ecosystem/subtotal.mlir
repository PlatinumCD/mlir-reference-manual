func.func @sum_probe() {
  %a = stablehlo.constant dense<[2, 7]> : tensor<2xi32>
  %b = stablehlo.constant dense<[5, 1]> : tensor<2xi32>
  %s = stablehlo.add %a, %b : tensor<2xi32>
  %observed = interpreter.probe %s, probe_id = "subtotal" : tensor<2xi32>
  %expected = stablehlo.constant dense<[7, 8]> : tensor<2xi32>
  check.expect_serialized_eq %expected, probe_id = "subtotal" : tensor<2xi32>
  return
}
