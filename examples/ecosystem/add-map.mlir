sdfg.sdfg (%A: !sdfg.array<4xi32>, %B: !sdfg.array<4xi32>)
    -> (%C: !sdfg.array<4xi32>) {
  sdfg.state @add {
    sdfg.map (%i) = (0) to (4) step (1) {
      %x = sdfg.load %A[%i] : !sdfg.array<4xi32> -> i32
      %y = sdfg.load %B[%i] : !sdfg.array<4xi32> -> i32
      %z = sdfg.tasklet(%x: i32, %y: i32) -> (i32) {
        %sum = arith.addi %x, %y : i32
        sdfg.return %sum : i32
      }
      sdfg.store %z, %C[%i] : i32 -> !sdfg.array<4xi32>
    }
  }
}
