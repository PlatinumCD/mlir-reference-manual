func.func @larger(%x: i32, %y: i32) -> i32 {
  %m = arith.maxsi %x, %y : i32
  return %m : i32
}

func.func @main() -> i32 {
  %a = arith.constant -2 : i32
  %b = arith.constant 3 : i32
  %answer = func.call @larger(%a, %b) : (i32, i32) -> i32
  return %answer : i32
}
