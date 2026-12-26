hal.executable private @blocks {
  hal.executable.variant public @example target(#hal.executable.target<"", "">) {
    hal.executable.export public @step layout(#hal.pipeline.layout<constants = 1, bindings = []>)
        count(%dev: !hal.device, %n: index) -> (index, index, index) {
      %one = arith.constant 1 : index
      %four = arith.constant 4 : index
      %count = arith.ceildivui %n, %four : index
      hal.return %count, %one, %one : index, index, index
    }
    builtin.module {
      func.func @step() {
        return
      }
    }
  }
}
