module attributes {gpu.container_module} {
  gpu.module @counters {
    gpu.func @sequence(%out : memref<128xi32, 1>) kernel
        attributes {known_block_size = array<i32: 32, 1, 1>} {
      %id = gpu.global_id x
      %value = arith.index_cast %id : index to i32
      memref.store %value, %out[%id] : memref<128xi32, 1>
      gpu.return
    }
  }

  func.func @main() -> i32 {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %blocks = arith.constant 4 : index
    %threads = arith.constant 32 : index
    %n = arith.constant 128 : index
    %none = arith.constant 0 : i32
    %sentinel = arith.constant -1 : i32

    %host = memref.alloc() : memref<128xi32>
    %device = gpu.alloc () : memref<128xi32, 1>
    gpu.memset %device, %sentinel : memref<128xi32, 1>, i32
    gpu.launch_func @counters::@sequence
        blocks in (%blocks, %one, %one) threads in (%threads, %one, %one)
        args(%device : memref<128xi32, 1>)
    gpu.memcpy %host, %device : memref<128xi32>, memref<128xi32, 1>
    gpu.dealloc %device : memref<128xi32, 1>

    // Count incorrect or unwritten elements on the host.
    %errors = scf.for %i = %zero to %n step %one
        iter_args(%count = %none) -> (i32) {
      %actual = memref.load %host[%i] : memref<128xi32>
      %expected = arith.index_cast %i : index to i32
      %wrong = arith.cmpi ne, %actual, %expected : i32
      %delta = arith.extui %wrong : i1 to i32
      %next = arith.addi %count, %delta : i32
      scf.yield %next : i32
    }
    memref.dealloc %host : memref<128xi32>
    return %errors : i32
  }
}
