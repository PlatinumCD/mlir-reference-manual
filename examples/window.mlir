func.func @in_window(%pixels: memref<4x6xi32>, %x: i32) -> i32 {
  %tile = memref.subview %pixels[1, 1][2, 3][1, 2]
      : memref<4x6xi32> to memref<2x3xi32, strided<[6, 2], offset: 7>>
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %five = arith.constant 5 : index
  memref.store %x, %tile[%one, %two] : memref<2x3xi32, strided<[6, 2], offset: 7>>
  %v = memref.load %pixels[%two, %five] : memref<4x6xi32>
  return %v : i32
}
