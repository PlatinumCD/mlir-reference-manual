func.func @tail_sum(%data: memref<10xi32>) -> i32 {
  %start = arith.constant 8 : index
  %pad = arith.constant 0 : i32
  %tail = vector.transfer_read %data[%start], %pad
      : memref<10xi32>, vector<4xi32>
  %sum = vector.reduction <add>, %tail : vector<4xi32> into i32
  return %sum : i32
}

func.func @main() -> i32 {
  %buf = memref.alloca() : memref<10xi32>
  %i = arith.constant 8 : index
  %j = arith.constant 9 : index
  %x = arith.constant 6 : i32
  %y = arith.constant 11 : i32
  memref.store %x, %buf[%i] : memref<10xi32>
  memref.store %y, %buf[%j] : memref<10xi32>
  %r = func.call @tail_sum(%buf) : (memref<10xi32>) -> i32
  return %r : i32
}
