hw.module @Deadline(in %clk: i1, in %req: i1, in %ack: i1) {
  %response = ltl.delay %ack, 1, 2 : i1
  %rule = ltl.implication %req, %response : i1, !ltl.sequence
  verif.clocked_assert %rule, posedge %clk : !ltl.property
  hw.output
}
