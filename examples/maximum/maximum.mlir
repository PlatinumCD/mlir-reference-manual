// RESTORED-LABEL: func.func @larger(
// RESTORED: arith.maxsi
// CHECK-LABEL: func.func @larger(
// CHECK-SAME: %[[X:.*]]: i32, %[[Y:.*]]: i32
// CHECK: %[[FLAG:.*]] = arith.cmpi sgt, %[[X]], %[[Y]] : i32
// CHECK: %[[MAX:.*]] = arith.select %[[FLAG]], %[[X]], %[[Y]] : i32
// CHECK: return %[[MAX]] : i32
func.func @larger(%x: i32, %y: i32) -> i32 {
  %m = arith.maxsi %x, %y : i32
  return %m : i32
}

// CHECK-LABEL: func.func @unsigned(
// CHECK: arith.maxui
func.func @unsigned(%x: i32, %y: i32) -> i32 {
  %m = arith.maxui %x, %y : i32
  return %m : i32
}
