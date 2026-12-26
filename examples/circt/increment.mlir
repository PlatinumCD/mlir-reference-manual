hw.module @Increment(in %x: !esi.channel<i8, ValidReady>,
                     out y: !esi.channel<i8, ValidReady>) {
  %data, %valid = esi.unwrap.vr %x, %ready : !esi.channel<i8, ValidReady>
  %one = hw.constant 1 : i8
  %next = comb.add %data, %one : i8
  %out, %ready = esi.wrap.vr %next, %valid : !esi.channel<i8, ValidReady>
  hw.output %out : !esi.channel<i8, ValidReady>
}
