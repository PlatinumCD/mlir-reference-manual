pir.cell @Legal {} {
  %clk, %ok, %reset, %active = pir.input : !seq.clock, i1, i1, i1
  %test = pir.bool_to_clocked_prop %ok
  %sample = pir.clocked %clk, %test : !seq.clock, !pir.clocked_property
  pir.assert_property %sample always disable iff %reset on %active
      : !pir.clocked_property
}
