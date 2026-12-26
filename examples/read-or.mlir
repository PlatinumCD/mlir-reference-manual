func.func @read_or(%data: memref<?xi32>, %pos: index, %fallback: i32) -> i32 {
  %c0 = arith.constant 0 : index
  %n = memref.dim %data, %c0 : memref<?xi32>
  %inside = arith.cmpi ult, %pos, %n : index
  cf.cond_br %inside, ^read, ^done(%fallback : i32)
^read:
  %v = memref.load %data[%pos] : memref<?xi32>
  cf.br ^done(%v : i32)
^done(%answer: i32):
  return %answer : i32
}
