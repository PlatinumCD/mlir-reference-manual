hw.module @Either(in %a: i1, in %b: i1, out y: i1) {
  %y = comb.or bin %a, %b : i1
  hw.output %y : i1
}
