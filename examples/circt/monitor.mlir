hw.module @Monitor(in %clk: !seq.clock, in %valid: i1,
                   in %ready: i1, in %data: i8) {
  %fire = comb.and %valid, %ready : i1
  sim.triggered %clk if %fire {
    %prefix = sim.fmt.literal "accepted 0x"
    %value = sim.fmt.hex %data, isUpper false specifierWidth 2 : i8
    %end = sim.fmt.literal "\0A"
    %line = sim.fmt.concat (%prefix, %value, %end)
    sim.proc.print %line
  }
  hw.output
}
