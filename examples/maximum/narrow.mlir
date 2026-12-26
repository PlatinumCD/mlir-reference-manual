// CHECK-LABEL: func.func @narrow(
// CHECK: arith.maxsi
// REJECT: failed to legalize operation 'arith.maxsi'
func.func @narrow(%x: i16, %y: i16) -> i16 {
  %m = arith.maxsi %x, %y : i16
  return %m : i16
}
