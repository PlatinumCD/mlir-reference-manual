func.func @prefix(%x: i32) -> (i32, i32) {
  %zero = arith.constant 0 : i32
  %offset, %total = iree_gpu.subgroup_scan(%x, identity = %zero : i32)
      cluster(size = 4) {
    ^bb0(%a: i32, %b: i32):
      %r = arith.addi %a, %b : i32
      iree_gpu.yield %r : i32
  } : i32
  return %offset, %total : i32, i32
}
