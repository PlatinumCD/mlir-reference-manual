func.func @choose_valid(%x: i32) -> i32 {
  %unused = ub.poison : i32
  %yes = arith.constant true
  %answer = arith.select %yes, %x, %unused : i32
  return %answer : i32
}
