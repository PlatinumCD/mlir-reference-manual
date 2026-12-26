func.func @mean(%left: i8, %right: i8) -> i8 {
  %a = arith.extui %left : i8 to i16
  %b = arith.extui %right : i8 to i16
  %sum = arith.addi %a, %b : i16
  %two = arith.constant 2 : i16
  %average = arith.divsi %sum, %two : i16
  %pixel = arith.trunci %average : i16 to i8
  return %pixel : i8
}
