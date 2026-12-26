gpu.module @counters {
  gpu.func @sequence(%out : memref<128xi32, 1>) kernel
      attributes {known_block_size = array<i32: 32, 1, 1>} {
    %id = gpu.global_id x
    %value = arith.index_cast %id : index to i32
    memref.store %value, %out[%id] : memref<128xi32, 1>
    gpu.return
  }
}
