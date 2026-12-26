hw.module @Priority(in %start: i1, in %cancel: i1) {
  %one = hw.constant true
  %allow = comb.xor bin %one, %cancel : i1
  %accept = comb.and bin %start, %allow : i1
  %conflict = comb.and bin %accept, %cancel : i1
  %ok = comb.xor bin %conflict, %one : i1
  verif.assert %ok : i1
  hw.output
}
