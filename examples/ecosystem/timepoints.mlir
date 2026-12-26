util.func public @latest() -> !stream.timepoint {
  %a = stream.test.timeline_op with() : () -> () => !stream.timepoint
  %b = stream.test.timeline_op await(%a) => with() : () -> () => !stream.timepoint
  %done = stream.timepoint.join max(%a, %b) => !stream.timepoint
  util.return %done : !stream.timepoint
}
