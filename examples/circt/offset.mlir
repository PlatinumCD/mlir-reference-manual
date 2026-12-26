hw.module @Offset(in %base: ui8, in %delta: si8, out full: si10, out low: ui8) {
  %sum = hwarith.add %base, %delta : (ui8, si8) -> si10
  %byte = hwarith.cast %sum : (si10) -> ui8
  hw.output %sum, %byte : si10, ui8
}
