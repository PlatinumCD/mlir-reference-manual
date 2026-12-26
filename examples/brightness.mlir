func.func @saturating_add(%x: i8, %y: i8) -> i8 {
  %max = arith.constant 255 : i8
  %low, %carry = arith.addui_extended %x, %y : i8, i1
  %answer = arith.select %carry, %max, %low : i8
  return %answer : i8
}
