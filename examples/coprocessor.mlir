llvm.func @configure(%v: vector<4xf32>) -> vector<4xf32> {
  %r = "vcix.v.iv"(%v) <{opcode = 3 : i64, imm = 5 : i64}>
      : (vector<4xf32>) -> vector<4xf32>
  llvm.return %r : vector<4xf32>
}

llvm.func @apply(%v: vector<[4]xf32>, %x: f32, %vl: i64)
    -> vector<[4]xf32> {
  %r = "vcix.v.sv"(%v, %x, %vl) <{opcode = 1 : i64}>
      : (vector<[4]xf32>, f32, i64) -> vector<[4]xf32>
  llvm.return %r : vector<[4]xf32>
}
