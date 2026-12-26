om.class private @Memory(%rows: !om.integer, %bytesPerRow: !om.integer)
    -> (bytes: !om.integer) {
  %n = om.integer.mul %rows, %bytesPerRow : !om.integer
  om.class.fields %n : !om.integer
}

om.class @Board() -> (capacity: !om.integer) {
  %rows = om.constant #om.integer<256 : si64> : !om.integer
  %width = om.constant #om.integer<4 : si64> : !om.integer
  %ram = om.object @Memory(%rows, %width)
      : (!om.integer, !om.integer) -> !om.class.type<@Memory>
  %size = om.object.field %ram["bytes"]
      : (!om.class.type<@Memory>) -> !om.integer
  %expected = om.constant #om.integer<1024 : si64> : !om.integer
  %ok = om.prop.eq %size, %expected : !om.integer
  %msg = om.constant "address map expects 1024 bytes" : !om.string
  om.property_assert %ok, %msg : i1
  om.class.fields %size : !om.integer
}
