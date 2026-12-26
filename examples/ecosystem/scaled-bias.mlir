func.func @scaled_bias(%x: !torch.vtensor<[2,3],f32>,
                       %b: !torch.vtensor<[3],f32>)
    -> !torch.vtensor<[2,3],f32> {
  %alpha = torch.constant.int 2
  %r = torch.aten.add.Tensor %x, %b, %alpha :
      !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32>, !torch.int
      -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}
