`timescale 1ns/1ps
// Teensy link test: a Teensy model sends frames (one nibble per CLK transition, wires skewed), a stand-in
// executor turns records into responses, and the Teensy model reads them back with the READY handshake.
module tb;
    reg lclk = 0, clk = 0;
    always #3.75 lclk = ~lclk;           // 133 MHz
    always #15 clk = ~clk;               // 33 MHz
    reg [3:0] t_d = 0; reg t_dir = 1, t_valid = 0, t_clk = 0, t_drive = 1;
    wire [3:0] d_out; wire d_oe, ready;
    // skew: data arrives up to 3 ns after CLK, VALID 1 ns
    wire [3:0] d_w; wire valid_w;
    assign #(2.9) d_w = d_oe ? d_out : (t_drive ? t_d : 4'bz);
    assign #(1) valid_w = t_valid;
    reg rec_rdreq = 0; wire [75:0] rec_q; wire rec_empty;
    reg resp_wr = 0; reg [47:0] resp_d = 0; wire resp_room;
    wire [15:0] n_ok, n_bad; wire ovf;
    teensy_link dut (.lclk(lclk), .clk(clk), .d_in(d_w), .dir_in(t_dir), .valid_in(valid_w), .clk_in(t_clk),
        .d_out(d_out), .d_oe(d_oe), .ready_out(ready), .rec_rdreq(rec_rdreq), .rec_q(rec_q), .rec_empty(rec_empty),
        .resp_wr(resp_wr), .resp_d(resp_d), .resp_room(resp_room), .n_ok(n_ok), .n_bad(n_bad), .ovf(ovf));

    // executor stand-in: every record -> response {seq, 5, 0, status = cmd[2:0], rdata = addr ^ wdata}
    reg [7:0] seq = 0; reg [1:0] pend = 0; integer nrec = 0;
    always @(posedge clk) begin
        rec_rdreq <= 0; resp_wr <= 0; pend <= {pend[0], rec_rdreq};
        if (pend[1]) begin
            resp_wr <= 1; resp_d <= {seq, 4'h5, 1'b0, rec_q[70:68], rec_q[63:32] ^ rec_q[31:0]}; seq <= seq + 1;
            nrec = nrec + 1;
        end else if (!rec_empty && !rec_rdreq && pend == 0) rec_rdreq <= 1;
    end

    task nib(input [3:0] n, input v); begin
        t_d = n; t_valid = v; t_clk = ~t_clk;  // one store
        #25;
    end endtask
    task frame(input [71:0] rec, input [3:0] flags, input corrupt); reg [87:0] f; reg [7:0] s; integer i; begin
        f = {8'd0, 4'hA, flags, rec}; s = 0;
        for (i = 0; i < 10; i = i + 1) s = s + f[8*i +: 8];
        f[87:80] = s ^ (corrupt ? 8'h01 : 8'h00);
        for (i = 0; i < 22; i = i + 1) nib(f[4*i +: 4], i == 0);
    end endtask
    // burst: header (marker B, wdata = n), then n words of 8 nibbles + check; bad_at = word whose check is wrong
    task burstw(input [7:0] hdr, input [31:0] addr, input [15:0] n, input [3:0] flags, input integer bad_at);
        reg [87:0] f; reg [7:0] s; reg [31:0] w; reg [3:0] c; integer i, k; begin
        f = {8'd0, 4'hB, flags, hdr, addr, 16'd0, n}; s = 0;
        for (i = 0; i < 10; i = i + 1) s = s + f[8*i +: 8];
        f[87:80] = s;
        for (i = 0; i < 22; i = i + 1) nib(f[4*i +: 4], i == 0);
        for (k = 0; k < n; k = k + 1) begin
            w = 32'hC0DE_0000 + k * 32'h0001_0003; c = k[3:0];
            for (i = 0; i < 8; i = i + 1) begin nib(w[4*i +: 4], 0); c = c + w[4*i +: 4]; end
            nib(c ^ (k == bad_at ? 4'h1 : 4'h0), 0);
        end
    end endtask
    task read_resp(output [47:0] r); integer i, k; begin
        r = 0;
        for (i = 0; i < 12; i = i + 1) begin
            t_clk = ~t_clk; k = 0;
            while (ready !== t_clk && k < 1000) begin #1; k = k + 1; end
            if (k >= 1000) begin $display("FAIL: READY timeout at nibble %0d", i); $finish; end
            #1 r[4*i +: 4] = d_w;
        end
    end endtask

    integer i, j, errs = 0; reg [47:0] r; reg [71:0] rec;
    initial begin
        #200;
        // three good frames, one corrupt, one cut short, then good again
        for (i = 0; i < 3; i = i + 1) frame({4'd6 + i, 4'h0, 32'hE000_0000 + i, 32'h1234_5600 + i}, 4'h1, 0);
        frame({4'd7, 4'h0, 32'hDEAD_BEEF, 32'h0}, 4'h1, 1);
        nib(4'h3, 1); nib(4'h3, 0); nib(4'h3, 0);                   // a partial frame
        frame({4'd3, 4'h0, 32'h0000_03D4, 32'h0000_1D00}, 4'h0, 0);
        for (i = 0; i < 40; i = i + 1) begin j = i; frame({4'd2, 4'hE, 32'h3DA + j, j}, 4'h0, 0); end   // a burst
        #500;
        $display("frames ok %0d bad %0d, records out %0d", n_ok, n_bad, nrec);
        if (n_ok != 44 || n_bad != 2 || nrec != 44) errs = errs + 1;
        // read back
        t_drive = 0; #20; t_dir = 0; #100;
        for (i = 0; i < 44; i = i + 1) begin
            read_resp(r);
            if (i < 3) rec = {4'd6 + i[3:0], 4'h0, 32'hE000_0000 + i, 32'h1234_5600 + i};
            else if (i == 3) rec = {4'd3, 4'h0, 32'h0000_03D4, 32'h0000_1D00};
            else begin j = i - 4; rec = {4'd2, 4'hE, 32'h3DA + j, j}; end
            if (r !== {i[7:0], 4'h5, 1'b0, rec[70:68], rec[63:32] ^ rec[31:0]}) begin
                $display("FAIL response %0d: %h", i, r); errs = errs + 1; end
        end
        // a response read cut short, then the full one again after re-entering read mode: nothing is lost
        t_dir = 1; #50; t_drive = 1; #50;
        frame({4'd6, 4'h0, 32'hAAAA_0000, 32'h5555}, 4'h1, 0);
        #500; t_drive = 0; #20; t_dir = 0; #100;
        t_clk = ~t_clk; #100; t_clk = ~t_clk; #100;                  // two nibbles, then leave
        t_dir = 1; #100; t_dir = 0; #100;
        read_resp(r);
        if (r !== {8'd44, 4'h5, 1'b0, 3'd6, 32'hAAAA_0000 ^ 32'h5555}) begin $display("FAIL restart: %h", r); errs = errs + 1; end
        // no response pending: READY must not echo
        t_clk = ~t_clk; #300;
        if (ready === t_clk) begin $display("FAIL: READY echoed with nothing to send"); errs = errs + 1; end
        // bursts: 20 words incrementing, then 5 at a fixed port, then one whose 3rd word is corrupt (2 stand)
        t_dir = 1; #50; t_drive = 1; #50;
        nrec = 0;
        burstw({4'd7, 4'h0}, 32'hD000_0000, 20, 4'h0, -1);
        burstw({4'd3, 4'hD}, 32'h0000_03C8, 5, 4'h2, -1);
        burstw({4'd7, 4'h0}, 32'hD000_1000, 6, 4'h0, 2);
        frame({4'd6, 4'h0, 32'hBBBB_0000, 32'h1}, 4'h1, 0);          // a normal frame after the broken burst
        #800;
        $display("after bursts: ok %0d bad %0d, records out %0d", n_ok, n_bad, nrec);
        if (nrec != 28 || n_bad != 3) begin $display("FAIL burst counts"); errs = errs + 1; end
        t_drive = 0; #20; t_dir = 0; #100;
        for (i = 0; i < 28; i = i + 1) begin
            read_resp(r);
            if (i < 20) begin j = i; rec = {4'd7, 4'h0, 32'hD000_0000 + 32'd4 * j, 32'hC0DE_0000 + j * 32'h0001_0003}; end
            else if (i < 25) begin j = i - 20; rec = {4'd3, 4'hD, 32'h0000_03C8, 32'hC0DE_0000 + j * 32'h0001_0003}; end
            else if (i < 27) begin j = i - 25; rec = {4'd7, 4'h0, 32'hD000_1000 + 32'd4 * j, 32'hC0DE_0000 + j * 32'h0001_0003}; end
            else rec = {4'd6, 4'h0, 32'hBBBB_0000, 32'h1};
            if (r[39:0] !== {4'h5, 1'b0, rec[70:68], rec[63:32] ^ rec[31:0]}) begin
                $display("FAIL burst response %0d: %h", i, r); errs = errs + 1; end
        end
        if (errs) $display("TEST FAILED (%0d)", errs); else $display("TEST PASSED");
        $finish;
    end
endmodule
