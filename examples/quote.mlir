func.func @quote(%price: i32, %fee: i32) -> i32 {
  %done, %subtotal = async.execute -> !async.value<i32> {
    %two = arith.constant 2 : i32
    %cost = arith.muli %price, %two : i32
    async.yield %cost : i32
  }
  %finished, %total = async.execute (%subtotal as %base: !async.value<i32>)
      -> !async.value<i32> {
    %sum = arith.addi %base, %fee : i32
    async.yield %sum : i32
  }
  %answer = async.await %total : !async.value<i32>
  return %answer : i32
}

func.func @main() -> i32 {
  %price = arith.constant 18 : i32
  %fee = arith.constant 6 : i32
  %v = func.call @quote(%price, %fee) : (i32, i32) -> i32
  return %v : i32
}
