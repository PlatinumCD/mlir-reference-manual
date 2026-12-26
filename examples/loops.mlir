func.func @double_then_add(%a: memref<8xi32>, %out: memref<8xi32>) {
  %tmp = memref.alloc() : memref<8xi32>
  affine.for %i = 0 to 8 {
    %x = affine.load %a[%i] : memref<8xi32>
    %twice = arith.addi %x, %x : i32
    affine.store %twice, %tmp[%i] : memref<8xi32>
  }
  affine.for %j = 0 to 8 {
    %x = affine.load %a[%j] : memref<8xi32>
    %again = affine.load %tmp[%j] : memref<8xi32>
    %v = arith.addi %again, %x : i32
    affine.store %v, %out[%j] : memref<8xi32>
  }
  memref.dealloc %tmp : memref<8xi32>
  return
}
