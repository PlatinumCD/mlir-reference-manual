module {
  ml_program.global private mutable @last(dense<0> : tensor<i32>) : tensor<i32>

  func.func @record(%new: tensor<i32>) -> (i32, i32) {
    %before = ml_program.global_load @last : tensor<i32>
    %prev = tensor.extract %before[] : tensor<i32>
    ml_program.global_store @last = %new : tensor<i32>
    %after = ml_program.global_load @last : tensor<i32>
    %now = tensor.extract %after[] : tensor<i32>
    return %prev, %now : i32, i32
  }
}
