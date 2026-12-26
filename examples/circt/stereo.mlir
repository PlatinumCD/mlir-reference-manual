hw.module.extern @Filter(in %sample: i32, out result: i32)

hw.module @Stereo(in %left: i32, in %right: i32, out l: i32, out r: i32) {
  %l = systemc.interop.verilated "leftFilter" @Filter
      (sample: %left: i32) -> (result: i32)
  %r = systemc.interop.verilated "rightFilter" @Filter
      (sample: %right: i32) -> (result: i32)
  hw.output %l, %r : i32, i32
}
