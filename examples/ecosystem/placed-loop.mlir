func.func @fill(%dst: memref<4xi32>, %value: i32) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %four = arith.constant 4 : index
  region.env_region #region.gpu_env<device = "XeGPU"> {
    scf.parallel (%i) = (%zero) to (%four) step (%one) {
      memref.store %value, %dst[%i] : memref<4xi32>
    } {mapping = [#gpu.loop_dim_map<processor = block_x,
         map = (d0) -> (d0), bound = (d0) -> (d0)>]}
    region.env_region_yield
  }
  return
}
