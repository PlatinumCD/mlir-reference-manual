#q = affine_map<(m,n,d,k) -> (m,d)>
#k = affine_map<(m,n,d,k) -> (k,d)>
#v = affine_map<(m,n,d,k) -> (k,n)>
#s = affine_map<(m,n,d,k) -> ()>
#o = affine_map<(m,n,d,k) -> (m,n)>
func.func @mix(%q: tensor<1x1xf32>, %k: tensor<2x1xf32>,
               %v: tensor<2x1xf32>) -> tensor<1x1xf32> {
  %one = arith.constant 1.0 : f32
  %dest = tensor.empty() : tensor<1x1xf32>
  %r = iree_linalg_ext.attention
      <indexing_maps = [#q, #k, #v, #s, #o]>
      ins(%q, %k, %v, %one : tensor<1x1xf32>, tensor<2x1xf32>, tensor<2x1xf32>, f32)
      outs(%dest : tensor<1x1xf32>) {
    ^bb0(%score: f32):
      iree_linalg_ext.yield %score : f32
  } -> tensor<1x1xf32>
  return %r : tensor<1x1xf32>
}
