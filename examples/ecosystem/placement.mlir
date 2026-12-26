func.func @tag(%x: i32, %scale: i32, %bias: i32) -> i32 {
  %product = region.env_region #region.gpu_env<device = "XeGPU"> -> i32 {
    %p = arith.muli %x, %scale : i32
    region.env_region_yield %p : i32
  }
  %result = region.env_region #region.gpu_env<device = "XeGPU"> -> i32 {
    %y = arith.addi %product, %bias : i32
    region.env_region_yield %y : i32
  }
  return %result : i32
}
