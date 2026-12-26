hw.module @SatAdd(in %a : i8, in %b : i8, out sum : i8) {
  %zero = hw.constant 0 : i1
  %max = hw.constant -1 : i8
  %aw = comb.concat %zero, %a : i1, i8
  %bw = comb.concat %zero, %b : i1, i8
  %total = comb.add %aw, %bw : i9
  %carry = comb.extract %total from 8 : (i9) -> i1
  %low = comb.extract %total from 0 : (i9) -> i8
  %sat = comb.mux %carry, %max, %low : i8
  hw.output %sat : i8
}

hw.module @ByteStage(in %clk : !seq.clock, in %rst : i1,
                     in %enable : i1, in %left : i8, in %right : i8,
                     out value : i8) {
  %sum = hw.instance "adder" @SatAdd(a: %left: i8, b: %right: i8) -> (sum: i8)
  %zero = hw.constant 0 : i8
  %q = seq.compreg.ce %sum, %clk, %enable reset %rst, %zero : i8
  hw.output %q : i8
}
