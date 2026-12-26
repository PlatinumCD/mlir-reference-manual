kanagawa.design @Board {
  kanagawa.container sym @Source {
    %port = kanagawa.port.output "data" sym @byte : i8
    %n = hw.constant 42 : i8
    kanagawa.port.write %port, %n : !kanagawa.portref<out i8>
  }
  kanagawa.container sym @Top top_level {
    %out = kanagawa.port.output "result" sym @result : i8
    %unit = kanagawa.container.instance @unit, <@Board::@Source>
    %ref = kanagawa.get_port %unit, @byte
        : !kanagawa.scoperef<@Board::@Source> -> !kanagawa.portref<out i8>
    %v = kanagawa.port.read %ref : !kanagawa.portref<out i8>
    kanagawa.port.write %out, %v : !kanagawa.portref<out i8>
  }
}
