func.func @async_copy(%dst : memref<2x7x5xf32, 3>, %src : memref<4x5xf32>) {
  %c0 = arith.constant 0 : index
  %copy = nvgpu.device_async_copy %src[%c0, %c0], %dst[%c0, %c0, %c0], 4
    : memref<4x5xf32> to memref<2x7x5xf32, 3>
  %group = nvgpu.device_async_create_group %copy
  nvgpu.device_async_wait %group numGroups = 0
  return
}
