hw.module @Split(in %clk: !seq.clock {dc.clock}, in %rst: i1 {dc.reset},
                 in %v: !dc.value<i8>,
                 out first: !dc.value<i8>, out second: !dc.value<i8>) {
  hw.output %v, %v : !dc.value<i8>, !dc.value<i8>
}
