func.func @score(%data: memref<?xi32>) -> i32 {
  %lo = arith.constant 0 : index
  %step = arith.constant 1 : index
  %init = arith.constant 0 : i32
  %n = memref.dim %data, %lo : memref<?xi32>
  %total = scf.for %i = %lo to %n step %step
      iter_args(%acc = %init) -> (i32) {
    %item = memref.load %data[%i] : memref<?xi32>
    %next = arith.addi %acc, %item : i32
    scf.yield %next : i32
  }
  return %total : i32
}
