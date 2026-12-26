module attributes {gpu.container_module} {
  func.func @increment(%data: memref<130xi32, 1>) {
    %one = arith.constant 1 : index
    %groups = arith.constant 3 : index
    %width = arith.constant 64 : index
    gpu.launch blocks(%bx, %by, %bz) in
                   (%gx = %groups, %gy = %one, %gz = %one)
               threads(%tx, %ty, %tz) in
                   (%sx = %width, %sy = %one, %sz = %one) {
      %base = arith.muli %bx, %sx : index
      %i = arith.addi %base, %tx : index
      %n = arith.constant 130 : index
      %inside = arith.cmpi ult, %i, %n : index
      scf.if %inside {
        %v = memref.load %data[%i] : memref<130xi32, 1>
        %c = arith.constant 1 : i32
        %next = arith.addi %v, %c : i32
        memref.store %next, %data[%i] : memref<130xi32, 1>
      }
      gpu.terminator
    }
    return
  }
}
