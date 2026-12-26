module @camera {
  func.func @green_gain() -> i32 {
    %gains = arith.constant dense<[3, 6, 2]> : tensor<3xi32>
    %one = arith.constant 1 : index
    %green = tensor.extract %gains[%one] : tensor<3xi32>
    return %green : i32
  }
}
