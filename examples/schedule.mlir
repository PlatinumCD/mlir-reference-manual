module attributes {transform.with_named_sequence} {
  func.func @twice(%x: i32, %y: i32) -> i32 {
    %a = arith.addi %x, %y : i32
    %b = arith.addi %x, %y : i32
    %out = arith.muli %a, %b : i32
    return %out : i32
  }
  transform.named_sequence @__transform_main(
      %root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    transform.print %f name = "before" : !transform.any_op
    transform.apply_cse to %f : !transform.any_op
    transform.yield
  }
}
