hw.module @Capture(in %c : i1, in %d : i8, out q : i8, out level : i1) {
  %clock = seq.to_clock %c
  %reg = seq.compreg %d, %clock : i8
  hw.output %reg, %c : i8, i1
}
