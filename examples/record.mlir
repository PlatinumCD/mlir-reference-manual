func.func @record(%p: memref<?xi32>, %i: index, %inc: i32) -> i32 {
  %old = memref.load %p[%i] : memref<?xi32>
  %new = arith.addi %old, %inc : i32
  memref.store %new, %p[%i] : memref<?xi32>
  return %old : i32
}
