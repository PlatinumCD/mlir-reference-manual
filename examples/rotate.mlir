func.func @rotate(%x: f32, %y: f32) -> (f32, f32) {
  %z = complex.create %x, %y : complex<f32>
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %i = complex.create %zero, %one : complex<f32>
  %rotated = complex.mul %z, %i : complex<f32>
  %real = complex.re %rotated : complex<f32>
  %imag = complex.im %rotated : complex<f32>
  return %real, %imag : f32, f32
}
