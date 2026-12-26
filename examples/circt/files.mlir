hw.module private @Flip(in %x: i1, out y: i1) {
  %one = hw.constant true
  %result = comb.xor %x, %one : i1
  hw.output %result : i1
}

emit.file "invert.sv" sym @rtl {
  emit.verbatim "// One-bit inverter"
  emit.ref @Flip
}
emit.file_list "sources.f", [@rtl] sym @sources
