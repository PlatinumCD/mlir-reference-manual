module tb;
  logic [7:0] a, b;
  logic clk = 0, rst = 0, go = 0;
  wire [7:0] result;
  wire done;
  MixPipe dut(.a(a), .b(b), .clk(clk), .rst(rst),
              .go(go), .result(result), .done(done));

  task automatic send(input bit reset, input bit valid,
                      input [7:0] x, input [7:0] y);
    reg [7:0] expected;
    a = x; b = y; go = valid; rst = reset;
    expected = (x + y) ^ x;
    #1 clk = 1;
    #1 clk = 0;
    // Present unrelated data before checking the captured transaction.
    a = ~x; b = ~y;
    #1;
    if (done !== (valid && !reset)) $fatal(1, "wrong done");
    if (done && result !== expected)
      $fatal(1, "expected %0d, got %0d", expected, result);
    if (done) $display("result=%0d", result);
  endtask

  initial begin
    send(1, 1, 4, 2);
    send(0, 1, 5, 3);
    send(0, 1, 2, 1);
    send(0, 0, 9, 8);
    send(0, 1, 250, 10);
    $display("PASS: reset, consecutive inputs, bubble and overflow");
    $finish;
  end
endmodule
