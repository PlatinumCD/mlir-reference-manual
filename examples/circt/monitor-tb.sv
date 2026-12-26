module tb;
  logic clk = 0;
  logic valid, ready;
  logic [7:0] data;
  Monitor dut(.*);

  task automatic tick(input logic v, r, input logic [7:0] d);
    valid = v; ready = r; data = d;
    #1 clk = 1;
    #1 clk = 0;
  endtask

  initial begin
    tick(0, 1, 8'h00);
    tick(1, 0, 8'h2a);
    tick(1, 0, 8'h2a);
    tick(1, 1, 8'h2a);
    tick(1, 1, 8'h07);
  end
endmodule
