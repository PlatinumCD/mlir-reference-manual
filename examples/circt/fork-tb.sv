module tb;
  logic clk = 0;
  logic rst, v_valid, first_ready, second_ready;
  logic [7:0] v;
  wire first_valid, second_valid, v_ready;
  wire [7:0] first, second;
  Split dut(.*);

  task automatic tick(input logic reset, offer, input logic [7:0] payload,
                      input logic a, b, input logic [2:0] transfers);
    rst = reset; v_valid = offer; v = payload;
    first_ready = a; second_ready = b;
    #1;
    if (!reset) begin
      if ({first_valid & first_ready, second_valid & second_ready,
           v_valid & v_ready} !== transfers)
        $fatal(1, "unexpected transfers for %0d, expected %b", v, transfers);
      if ((first_valid && first !== v) || (second_valid && second !== v))
        $fatal(1, "wrong payload");
    end
    clk = 1;
    #1 clk = 0;
  endtask

  initial begin
    tick(1, 0,  0, 0, 0, 3'b000);
    tick(0, 1, 42, 1, 0, 3'b100);
    tick(0, 1, 42, 1, 0, 3'b000);
    tick(0, 1, 42, 1, 1, 3'b011);
    tick(0, 1,  7, 1, 1, 3'b111);
    tick(0, 1,  9, 0, 1, 3'b010);
    tick(0, 1,  9, 1, 0, 3'b101);
    tick(0, 0,  0, 1, 1, 3'b000);
    $display("PASS: each receiver got 42, 7, 9 once");
    $finish;
  end
endmodule
