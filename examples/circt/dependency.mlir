rtg.test @dependency() {
  %zero = rtg.constant #rtgtest.zero
  %dest = rtg.constant #rtgtest.a0
  %tmp = rtg.virtual_reg [#rtgtest.t0, #rtgtest.t1]
  %seven = rtg.constant 7 : i12
  %six = rtg.constant 6 : i12
  rtgtest.addi %tmp, %zero, %seven
  rtgtest.addi %dest, %tmp, %six
  rtgtest.add %dest, %dest, %tmp
}
