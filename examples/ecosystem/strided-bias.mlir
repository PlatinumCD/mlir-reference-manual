func.func @channel_add(%x: !util.buffer, %b: !util.buffer, %y: !util.buffer) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %three = arith.constant 3 : index
  vmvx.binary op("add" : f32)
      lhs(%x offset %zero strides[%three, %one] : !util.buffer)
      rhs(%b offset %zero strides[%zero, %one] : !util.buffer)
      out(%y offset %zero strides[%three, %one] : !util.buffer)
      sizes(%two, %three)
  return
}
