func.func @adjust(%x: f32, %d: f32) -> f32 {
  %y = "photo.brighten"(%x, %d) : (f32, f32) -> f32
  return %y : f32
}
