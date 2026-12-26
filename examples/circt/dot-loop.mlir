func.func @dot(%a: memref<4xi32>, %b: memref<4xi32>) -> i32 {
  %zero = arith.constant 0 : i32
  %result = affine.for %i = 0 to 4 iter_args(%sum = %zero) -> (i32) {
    %x = affine.load %a[%i] : memref<4xi32>
    %y = affine.load %b[%i] : memref<4xi32>
    %p = arith.muli %x, %y : i32
    %next = arith.addi %sum, %p : i32
    affine.yield %next : i32
  }
  return %result : i32
}
