func.func @broken(%take: i1, %x: i32) -> i32 {
  // expected-error@+1 {{successor operand type #0}}
  %r = scf.if %take -> (i32) {
    scf.yield %x : i32
  } else {
    // expected-note@+1 {{region branch point}}
    scf.yield %take : i1
  }
  return %r : i32
}
