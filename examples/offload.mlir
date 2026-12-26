func.func @offset(%samples: memref<8xf32>) {
  %lo = arith.constant 0 : index
  %hi = arith.constant 8 : index
  %step = arith.constant 1 : index
  acc.parallel {
    acc.loop gang vector control(%i : index) =
        (%lo : index) to (%hi : index) step (%step : index) {
      %x = memref.load %samples[%i] : memref<8xf32>
      %one = arith.constant 1.0 : f32
      %next = arith.addf %x, %one : f32
      memref.store %next, %samples[%i] : memref<8xf32>
      acc.yield
    } independent
    acc.yield
  }
  return
}
