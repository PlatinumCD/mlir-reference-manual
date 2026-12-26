hw.module @Tap(in %ok: i1, in %bits: i8, out copy: i8) {
  %record = dbg.struct {"valid": %ok, "data": %bits} : i1, i8
  dbg.variable "request", %record : !dbg.struct
  hw.output %bits : i8
}
