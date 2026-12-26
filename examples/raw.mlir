func.func @raw_buffer_load(%buf: memref<64xi32>, %idx: i32) -> i32 {
  %0 = amdgpu.raw_buffer_load boundsCheck(true) %buf[%idx]
      : memref<64xi32>, i32 -> i32
  func.return %0 : i32
}
