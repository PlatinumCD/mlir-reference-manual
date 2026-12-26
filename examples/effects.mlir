func.func @record(%log: memref<1xi32>, %x: i32, %enabled: i1) {
  %zero = arith.constant 0 : index
  %unused = arith.addi %x, %x : i32
  scf.if %enabled {
    memref.store %x, %log[%zero] : memref<1xi32>
  }
  return
}

func.func @quotient_or_zero(%x: i32, %d: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %ok = arith.cmpi ne, %d, %zero : i32
  %out = scf.if %ok -> (i32) {
    %q = arith.divui %x, %d : i32
    scf.yield %q : i32
  } else {
    scf.yield %zero : i32
  }
  return %out : i32
}

func.func @observe(%a: memref<4xi32>, %b: memref<4xi32>, %v: i32)
    -> (i32, i32, i32) {
  %i = arith.constant 1 : index
  %first = memref.load %a[%i] : memref<4xi32>
  %second = memref.load %a[%i] : memref<4xi32>
  memref.store %v, %b[%i] : memref<4xi32>
  %third = memref.load %a[%i] : memref<4xi32>
  return %first, %second, %third : i32, i32, i32
}
