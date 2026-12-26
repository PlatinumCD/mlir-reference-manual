gpu.module @tiles {
  gpu.func @copy(%src: memref<24x32xf32, 1>, %dst: memref<8x16xf32, 1>) kernel {
    %s = memref.memory_space_cast %src :
        memref<24x32xf32, 1> to memref<24x32xf32>
    %d = memref.memory_space_cast %dst :
        memref<8x16xf32, 1> to memref<8x16xf32>
    %sd = xegpu.create_nd_tdesc %s :
        memref<24x32xf32> -> !xegpu.tensor_desc<8x16xf32>
    %dd = xegpu.create_nd_tdesc %d :
        memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
    %v = xegpu.load_nd %sd[8, 16] :
        !xegpu.tensor_desc<8x16xf32> -> vector<8xf32>
    xegpu.store_nd %v, %dd[0, 0] :
        vector<8xf32>, !xegpu.tensor_desc<8x16xf32>
    gpu.return
  }
}
