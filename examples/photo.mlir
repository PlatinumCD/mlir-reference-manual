irdl.dialect @photo {
  irdl.operation @brighten {
    %small = irdl.is f32
    %large = irdl.is f64
    %channel = irdl.any_of(%small, %large)
    irdl.operands(pixel: %channel, delta: %channel)
    irdl.results(output: %channel)
  }
}
