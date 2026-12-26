func.func @how_many_pairs() -> index {
  %count = index.constant 4294967298
  %two = index.constant 2
  %pairs = index.divu %count, %two
  return %pairs : index
}
