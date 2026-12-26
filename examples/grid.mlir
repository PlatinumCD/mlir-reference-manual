func.func @grid() -> tensor<2xindex> {
  %a = shape.const_shape [3, 1] : tensor<2xindex>
  %b = shape.const_shape [1, 4] : tensor<2xindex>
  %ok = shape.cstr_broadcastable %a, %b : tensor<2xindex>, tensor<2xindex>
  %grid = shape.assuming %ok -> tensor<2xindex> {
    %out = shape.broadcast %a, %b : tensor<2xindex>, tensor<2xindex> -> tensor<2xindex>
    shape.assuming_yield %out : tensor<2xindex>
  }
  return %grid : tensor<2xindex>
}
