pdl.pattern @double : benefit(1) {
  %t = pdl.type : i32
  %x = pdl.operand : %t
  %root = pdl.operation "arith.addi"(%x, %x : !pdl.value, !pdl.value)
      -> (%t : !pdl.type)
  pdl.rewrite %root {
    %attr = pdl.attribute = 1 : i32
    %one = pdl.operation "arith.constant" {"value" = %attr}
        -> (%t : !pdl.type)
    %shift = pdl.result 0 of %one
    %result = pdl.operation "arith.shli"(%x, %shift : !pdl.value, !pdl.value)
        -> (%t : !pdl.type)
    pdl.replace %root with %result
  }
}
