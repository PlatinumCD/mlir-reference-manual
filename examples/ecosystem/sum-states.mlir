func.func @main(%a: memref<4xi32>) -> i32 {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %four = arith.constant 4 : index
  %init = arith.constant 0 : i32
  %answer = scf.for %i = %zero to %four step %one
      iter_args(%s = %init) -> (i32) {
    %x = memref.load %a[%i] : memref<4xi32>
    %next = arith.addi %s, %x : i32
    scf.yield %next : i32
  }
  return %answer : i32
}
