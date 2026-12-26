module {
  func.func private @step(%x: i32) -> i32 {
    return %x : i32
  }
  module @filters {
    func.func private @step(%x: i32) -> i32 {
      %one = arith.constant 1 : i32
      %next = arith.addi %x, %one : i32
      return %next : i32
    }
    func.func @apply(%x: i32) -> i32 {
      %v = func.call @step(%x) : (i32) -> i32
      return %v : i32
    }
  }
}
