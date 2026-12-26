hw.module @MixPipe(in %a: i8, in %b: i8, in %go: i1,
                   in %clk: !seq.clock, in %rst: i1,
                   out result: i8, out done: i1) {
  %out, %valid = pipeline.scheduled(%x : i8 = %a, %y : i8 = %b)
      clock(%clk) reset(%rst) go(%go) entryEn(%en0) -> (r: i8) {
    %sum = comb.add %x, %y : i8
    pipeline.stage ^finish
  ^finish(%en1: i1):
    %s = pipeline.src %sum : i8
    %oldX = pipeline.src %x : i8
    %v = comb.xor %s, %oldX : i8
    pipeline.return %v : i8
  }
  hw.output %out, %valid : i8, i1
}
