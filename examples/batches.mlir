module {
  func.func private @split(%count: i32, %width: i32) -> (i32, i32) {
    %full = arith.divui %count, %width : i32
    %tail = arith.remui %count, %width : i32
    return %full, %tail : i32, i32
  }
  func.func @last_batch(%count: i32) -> i32 {
    %eight = arith.constant 8 : i32
    %full, %tail = func.call @split(%count, %eight) : (i32, i32) -> (i32, i32)
    return %tail : i32
  }
}
