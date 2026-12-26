func.func @positions(%output: memref<10xindex>) {
  %lo = arith.constant 0 : index
  %hi = arith.constant 10 : index
  %step = arith.constant 1 : index
  scf.parallel (%i) = (%lo) to (%hi) step (%step) {
    memref.store %i, %output[%i] : memref<10xindex>
    scf.reduce
  }
  return
}
