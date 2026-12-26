hw.module @Count(in %clk: i1, in %reset: i1, out value: i8) {
  %clock = seq.to_clock %clk
  %zero = hw.constant 0 : i8
  %one = hw.constant 1 : i8
  %q = seq.compreg %next, %clock reset %reset, %zero : i8
  %next = comb.add %q, %one : i8
  hw.output %q : i8
}

func.func @main() {
  %low = arith.constant false
  %high = arith.constant true
  arc.sim.instantiate @Count as %m {
    arc.sim.set_input %m, "reset" = %high : i1, !arc.sim.instance<@Count>
    arc.sim.set_input %m, "clk" = %low : i1, !arc.sim.instance<@Count>
    arc.sim.step %m : !arc.sim.instance<@Count>
    arc.sim.set_input %m, "clk" = %high : i1, !arc.sim.instance<@Count>
    arc.sim.step %m : !arc.sim.instance<@Count>
    %a = arc.sim.get_port %m, "value" : i8, !arc.sim.instance<@Count>
    arc.sim.emit "reset", %a : i8

    arc.sim.set_input %m, "reset" = %low : i1, !arc.sim.instance<@Count>
    arc.sim.set_input %m, "clk" = %low : i1, !arc.sim.instance<@Count>
    arc.sim.step %m : !arc.sim.instance<@Count>
    arc.sim.set_input %m, "clk" = %high : i1, !arc.sim.instance<@Count>
    arc.sim.step %m : !arc.sim.instance<@Count>
    %b = arc.sim.get_port %m, "value" : i8, !arc.sim.instance<@Count>
    arc.sim.emit "rise", %b : i8

    arc.sim.step %m : !arc.sim.instance<@Count>
    %c = arc.sim.get_port %m, "value" : i8, !arc.sim.instance<@Count>
    arc.sim.emit "held", %c : i8

    arc.sim.set_input %m, "clk" = %low : i1, !arc.sim.instance<@Count>
    arc.sim.step %m : !arc.sim.instance<@Count>
    arc.sim.set_input %m, "clk" = %high : i1, !arc.sim.instance<@Count>
    arc.sim.step %m : !arc.sim.instance<@Count>
    %d = arc.sim.get_port %m, "value" : i8, !arc.sim.instance<@Count>
    arc.sim.emit "rise", %d : i8
  }
  return
}
