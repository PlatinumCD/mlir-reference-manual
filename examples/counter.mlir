func.func @increment_if(%take: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  %zero = arith.constant 0 : i32
  %answer = scf.if %take -> (i32) {
    %next = arith.addi %x, %one : i32
    scf.yield %next : i32
  } else {
    %same = arith.addi %x, %zero : i32
    scf.yield %same : i32
  }
  return %answer : i32
}

func.func @main() -> i32 {
  %take = arith.constant true
  %start = arith.constant 41 : i32
  %value = func.call @increment_if(%take, %start) : (i1, i32) -> i32
  return %value : i32
}
