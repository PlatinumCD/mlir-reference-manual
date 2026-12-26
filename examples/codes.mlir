!q = !quant.uniform<i8:f32, 0.25:5>

func.func @restore(%codes: tensor<4xi8>) -> tensor<4xf32> {
  %with_scale = quant.scast %codes : tensor<4xi8> to tensor<4x!q>
  %values = quant.dcast %with_scale : tensor<4x!q> to tensor<4xf32>
  return %values : tensor<4xf32>
}
