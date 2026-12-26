fsm.machine @Gate(%start: i1, %cancel: i1, %done: i1) -> (i1)
    attributes {initialState = "Idle", resNames = ["busy"],
                argNames = ["start", "cancel", "done"]} {
  %off = hw.constant false
  %on = hw.constant true
  fsm.state @Idle output {
    fsm.output %off : i1
  } transitions {
    fsm.transition @Idle guard { fsm.return %cancel }
    fsm.transition @Busy guard { fsm.return %start }
  }
  fsm.state @Busy output {
    fsm.output %on : i1
  } transitions {
    fsm.transition @Idle guard {
      %stop = comb.or %cancel, %done : i1
      fsm.return %stop
    }
  }
}
