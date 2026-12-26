module attributes {transform.with_named_sequence} {
  func.func @chunk(%x: tensor<96xf32>) -> tensor<96xf32> {
    %r = arith.addf %x, %x : tensor<96xf32>
    return %r : tensor<96xf32>
  }
  transform.named_sequence @__transform_main(
      %root: !transform.any_op {transform.readonly}) {
    %add = transform.structured.match ops{["arith.addf"]} in %root
        : (!transform.any_op) -> !transform.any_op
    %input = transform.get_operand %add[0]
        : (!transform.any_op) -> !transform.any_value
    transform.iree.match.dim_is_multiple_of %input[0], 32 : !transform.any_value
    transform.print %add name = "full groups" : !transform.any_op
    transform.yield
  }
}
