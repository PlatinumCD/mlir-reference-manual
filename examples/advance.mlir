func.func @advance(%base: index, %step: index) -> index {
  %next = index.add %base, %step
  return %next : index
}
