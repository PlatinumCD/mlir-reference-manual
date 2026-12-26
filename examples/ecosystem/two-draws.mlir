func.func @two_draws() -> (i64, i64) {
  %x = torch_c.get_next_seed : () -> i64
  %y = torch_c.get_next_seed : () -> i64
  return %x, %y : i64, i64
}
