func.func @mix(%a: i8, %b: i8) -> i8 {
  %sum = arith.addi %a, %b : i8
  %result = arith.xori %sum, %a : i8
  return %result : i8
}
