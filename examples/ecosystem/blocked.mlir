func.func @double(%src: memref<10xf32>, %dst: memref<10xf32>) {
  %loop = krnl.define_loops 1
  %block, %inner = krnl.block %loop 4 :
      (!krnl.loop) -> (!krnl.loop, !krnl.loop)
  krnl.iterate(%block, %inner) with (%loop -> %i = 0 to 10) {
    %x = krnl.load %src[%i] : memref<10xf32>
    %twice = arith.addf %x, %x : f32
    krnl.store %twice, %dst[%i] : memref<10xf32>
  }
  return
}
