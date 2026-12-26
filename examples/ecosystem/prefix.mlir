memref.global "private" constant @data : memref<4xi32> = dense<[3, 1, 4, 2]>
func.func @main() -> i32 {
  %x = memref.get_global @data : memref<4xi32>
  %out = memref.alloca() : memref<4xi32>
  %acc = memref.alloca() : memref<i32>
  %seed = arith.constant 10 : i32
  memref.store %seed, %acc[] : memref<i32>
  tm_tensor.scan dimension(0) inclusive(false)
      ins(%x : memref<4xi32>)
      outs(%out, %acc : memref<4xi32>, memref<i32>) {
    ^bb0(%prefix: i32, %value: i32):
      %sum = arith.addi %prefix, %value : i32
      tm_tensor.yield %sum : i32
  }
  %last = arith.constant 3 : index
  %result = memref.load %out[%last] : memref<4xi32>
  return %result : i32
}
