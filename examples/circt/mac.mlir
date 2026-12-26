hw.module @Mac(in %a: i4, in %b: i4, in %c: i4, out y: i4) {
  %p = comb.mul %a, %b : i4
  %sum = comb.add %p, %c : i4
  hw.output %sum : i4
}
