hw.module private @Compare(in %x: i8, in %y: i8, out diff: !probe.ref<i8>) {
  %d = comb.xor %x, %y : i8
  %p = probe.send %d : i8
  hw.output %p : !probe.ref<i8>
}

hw.module @Observe(in %a: i8, in %b: i8, out mask: i8) {
  %p = hw.instance "unit" @Compare(x: %a: i8, y: %b: i8)
      -> (diff: !probe.ref<i8>)
  %value = probe.read %p : <i8>
  hw.output %value : i8
}
