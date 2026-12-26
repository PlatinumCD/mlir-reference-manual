func.func @together(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {
  %x = iree_gpu.value_barrier %a : vector<4xf32>
  %y = iree_gpu.value_barrier %b : vector<4xf32>
  %s = arith.addf %x, %y : vector<4xf32>
  return %s : vector<4xf32>
}
