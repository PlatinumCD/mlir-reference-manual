func.func @linear(%a: f32, %x: f32, %b: f32) -> f32 {
  %product = arith.mulf %a, %x fastmath<contract> : f32
  %sum = arith.addf %product, %b fastmath<contract> : f32
  return %sum : f32
}
