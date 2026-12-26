llvm.func @lane64() -> i32 {
  %all = llvm.mlir.constant(-1 : i32) : i32
  %zero = llvm.mlir.constant(0 : i32) : i32
  %lo = rocdl.mbcnt.lo %all, %zero : (i32, i32) -> i32
  %lane = rocdl.mbcnt.hi %all, %lo : (i32, i32) -> i32
  llvm.return %lane : i32
}
