hw.module private @Delta(in %x : i4, in %y : i4, out d : i4) {
  %diff = comb.sub %x, %y : i4
  hw.output %diff : i4
}

hw.module @Both(in %a : i4, in %b : i4, out ab : i4, out ba : i4) {
  %first = hw.instance "forward" @Delta(x: %a: i4, y: %b: i4) -> (d: i4)
  %second = hw.instance "backward" @Delta(x: %b: i4, y: %a: i4) -> (d: i4)
  hw.output %first, %second : i4, i4
}
