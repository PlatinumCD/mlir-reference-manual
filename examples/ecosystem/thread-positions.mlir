#layout = #iree_map.pack_layout<((8, 4)) : ((1, 0))>

func.func @positions() -> vector<32xindex> {
  %idx = vector.step : vector<32xindex>
  %r = iree_vector_ext.to_layout %idx to layout(#layout) : vector<32xindex>
  return %r : vector<32xindex>
}

builtin.module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(
      %root: !transform.any_op {transform.readonly}) {
    %fn = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.iree.test_gpu_vector_distribution %fn : !transform.any_op
    transform.yield
  }
}
