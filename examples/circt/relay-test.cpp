#include "Relay.h"
#include <iostream>

int sc_main(int, char **) {
  sc_signal<sc_uint<8>> input("input"), output("output");
  Relay relay("relay");
  relay.source(input);
  relay.target(output);

  for (unsigned value : {42u, 7u, 255u}) {
    input.write(value);
    std::cout << "drive " << value << ", before " << output.read();
    sc_start(1, SC_NS);
    std::cout << ", after " << output.read() << "\n";
    if (output.read().to_uint() != value)
      return 1;
  }
  return 0;
}
