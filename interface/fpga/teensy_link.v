// Host link over the carrier's J3 debug header, from a Teensy 4.1 (interface/teensy/): a second way into the same
// executor as the JTAG stream, about three orders of magnitude faster.
//
// J3 pins (hw/placement page, "Teensy 4.1 cable"):
//   DBG0-3  D[3:0]  data nibble, both ways   DBG4 DIR    Teensy -> FPGA: 1 = Teensy drives D, 0 = FPGA drives D
//   DBG5    VALID   Teensy -> FPGA: set on the first nibble of a frame          DBG6 CLK   Teensy -> FPGA
//   DBG7    READY   FPGA -> Teensy
//
// Everything is sampled with lclk (133 MHz) and every CLK *transition* (either direction) moves one nibble, so the
// Teensy writes data, VALID and the CLK toggle in one store. The FPGA sees the CLK edge after the synchroniser and
// takes D/VALID/DIR from the sample one lclk later, so skew between the wires up to one lclk is harmless. The Teensy
// must leave at least 3 lclk periods (22.5 ns) between stores.
//
// Write mode (DIR = 1): frames of 22 nibbles, least significant nibble first, 88 bits:
//   [71:0] record {cmd, be_n, addr, wdata} as the JTAG stream   [75:72] flags (bit 0: respond)   [79:76] 4'hA
//   [87:80] checksum: the sum of bytes 0-9, mod 256
// A frame with a bad marker or checksum, or cut short by a new VALID, is dropped and counted; a floating J3
// (no Teensy) therefore never reaches the bus. READY = room for at least 64 more records.
//
// Burst (2.4x the write rate): a header frame as above but with marker 4'hB, whose record gives cmd, be_n and the
// first address, and whose wdata[15:0] is the word count n (1-65535); flags bit 1 = keep the address (a FIFO-like
// port) instead of adding 4 per word. Then n words of 9 nibbles each, VALID low: 8 data nibbles (least
// significant first) and a check nibble = (sum of the 8 data nibbles + the word's index) mod 16. Each word becomes
// one record {cmd, be_n, addr + 4i, data}. A word that fails its check ends the burst (counted bad; the words
// before it stand); so does a VALID or leaving write mode. The Teensy watches READY between words as between frames.
//
// Read mode (DIR = 0, Teensy pins switched to inputs first): the FPGA drives D. Each CLK transition asks for the
// next nibble of the oldest response; once it is on D (one lclk later) the FPGA copies the CLK level onto READY, so the Teensy
// toggles CLK, waits for READY == CLK, reads D. Responses are 12 nibbles (48 bits):
//   [31:0] read data   [34:32] PCI status   [35] 0   [39:36] 4'h5   [47:40] sequence number
// A response is popped after its last nibble. Going into read mode restarts at nibble 0 of the current response.
module teensy_link (
    input  wire        lclk,
    input  wire        clk,          // executor clock
    input  wire [3:0]  d_in,
    input  wire        dir_in, valid_in, clk_in,
    output reg  [3:0]  d_out = 4'd0,
    output reg         d_oe = 1'b0,
    output reg         ready_out = 1'b0,
    // records to the executor (clk domain)
    input  wire        rec_rdreq,
    output wire [75:0] rec_q,
    output wire        rec_empty,
    // responses from the executor (clk domain)
    input  wire        resp_wr,
    input  wire [47:0] resp_d,
    output wire        resp_room,    // at least 16 free entries
    // status (lclk domain; display only)
    output reg  [15:0] n_ok = 0,
    output reg  [15:0] n_bad = 0,
    output reg         ovf = 1'b0,
    output wire [7:0]  pins          // {READY, DIR, VALID, CLK, D[3:0]} as seen here (wiring test)
);
    // ------------------------------------------------------------ synchronise: {dir, valid, clk, d}
    reg [6:0] s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    always @(posedge lclk) begin
        s1 <= {dir_in, valid_in, clk_in, d_in};
        s2 <= s1; s3 <= s2; s4 <= s3;
    end
    wire       edge_  = s3[4] ^ s4[4];   // CLK changed between s4 and s3 ...
    wire [3:0] nib    = s2[3:0];         // ... so take the data one sample later
    wire       vld    = s2[5];
    wire       dir    = s2[6];
    reg        rm_q   = 1'b0;
    wire       wmode  = dir & s3[6];     // stable high for two samples
    wire       rmode  = !dir & !s3[6];
    assign pins = {ready_out, s2[6:0]};

    // ------------------------------------------------------------ write mode: frame assembly
    reg  [87:0] fr = 0;
    reg  [4:0]  idx = 0;                 // nibbles received in this frame
    reg  [3:0]  lo = 0;
    reg  [7:0]  sum = 0;
    reg         fin = 1'b0;
    reg         wrreq = 1'b0;
    reg  [75:0] wdata = 0;
    reg         burst = 1'b0;            // words follow
    reg  [15:0] bleft = 0, bi = 0;       // words still to come, index of this one
    reg  [31:0] baddr = 0, bacc = 0;
    reg  [7:0]  bhdr = 0;                // {cmd, be_n}
    reg         binc = 1'b0;
    reg  [3:0]  bn = 0, bsum = 0;        // nibble within the word, running sum
    wire [8:0]  wrusedw;
    wire        wrfull;
    always @(posedge lclk) begin
        wrreq <= 1'b0; fin <= 1'b0;
        if (wmode && edge_) begin
            if (vld) begin
                if (idx != 0 || burst) n_bad <= n_bad + 1'b1; // previous frame or burst cut short
                burst <= 1'b0;
                fr <= {nib, fr[87:4]}; idx <= 5'd1; lo <= nib; sum <= 0;
            end else if (idx != 0) begin
                fr <= {nib, fr[87:4]};
                if (idx[0]) begin                              // high nibble of a byte
                    if (idx < 5'd20) sum <= sum + {nib, lo};   // bytes 0-9 are summed; byte 10 is the checksum
                end else lo <= nib;
                if (idx == 5'd21) begin idx <= 0; fin <= 1'b1; end
                else idx <= idx + 1'b1;
            end else if (burst) begin
                if (bn != 4'd8) begin
                    bacc <= {nib, bacc[31:4]}; bsum <= bsum + nib; bn <= bn + 1'b1;
                end else begin
                    bn <= 0; bsum <= 0;
                    if (nib == bsum + bi[3:0]) begin
                        if (wrfull) ovf <= 1'b1;
                        else begin wrreq <= 1'b1; wdata <= {4'h0, bhdr, baddr, bacc}; n_ok <= n_ok + 1'b1; end
                        if (binc) baddr <= baddr + 32'd4;
                        bi <= bi + 1'b1; bleft <= bleft - 1'b1;
                        if (bleft == 16'd1) burst <= 1'b0;
                    end else begin
                        burst <= 1'b0; n_bad <= n_bad + 1'b1;
                    end
                end
            end
        end
        if (fin) begin
            if (fr[79:76] == 4'hA && fr[87:80] == sum) begin
                if (wrfull) ovf <= 1'b1;
                else begin wrreq <= 1'b1; wdata <= fr[75:0]; n_ok <= n_ok + 1'b1; end
            end else if (fr[79:76] == 4'hB && fr[87:80] == sum && fr[15:0] != 16'd0) begin
                burst <= 1'b1; bleft <= fr[15:0]; bi <= 0; bn <= 0; bsum <= 0;
                baddr <= fr[63:32]; bhdr <= fr[71:64]; binc <= !fr[73];
            end else n_bad <= n_bad + 1'b1;
        end
        if (!wmode && !s3[6]) begin idx <= 0; burst <= 1'b0; end  // leaving write mode abandons a partial frame
    end

    dcfifo #(
        .intended_device_family("Cyclone IV E"), .lpm_type("dcfifo"),
        .lpm_width(76), .lpm_numwords(512), .lpm_widthu(9), .lpm_showahead("OFF"),
        .overflow_checking("ON"), .underflow_checking("ON"), .use_eab("ON"),
        .rdsync_delaypipe(4), .wrsync_delaypipe(4)
    ) recs (
        .data(wdata), .wrclk(lclk), .wrreq(wrreq), .wrfull(wrfull), .wrusedw(wrusedw),
        .q(rec_q), .rdclk(clk), .rdreq(rec_rdreq), .rdempty(rec_empty),
        .aclr(1'b0), .rdfull(), .rdusedw(), .wrempty()
    );

    // ------------------------------------------------------------ read mode: responses out
    wire [47:0] rq;
    wire        rempty;
    reg         rpop = 1'b0;
    reg  [3:0]  ridx = 0;
    reg         want = 1'b0;
    reg         echo = 1'b0, echo_lvl = 1'b0;   // READY follows D by one lclk, so D has settled when the Teensy sees it
    wire [7:0]  r_wrusedw;
    always @(posedge lclk) begin
        rpop <= 1'b0;
        echo <= 1'b0;
        rm_q <= rmode;
        d_oe <= rmode;
        if (rmode && !rm_q) begin                              // just entered read mode
            ridx <= 0; want <= 1'b0; ready_out <= s3[4];       // READY != the level the first toggle gives
        end else if (rmode) begin
            if (echo) ready_out <= echo_lvl;
            if (edge_) want <= 1'b1;
            if ((want || edge_) && !rempty && !rpop && !echo) begin
                d_out <= rq[4 * ridx +: 4];
                echo <= 1'b1; echo_lvl <= s3[4];
                want <= 1'b0;
                if (ridx == 4'd11) begin ridx <= 0; rpop <= 1'b1; end
                else ridx <= ridx + 1'b1;
            end
        end else
            ready_out <= wrusedw < 9'd448;                     // write mode: room for 64 frames
    end

    dcfifo #(
        .intended_device_family("Cyclone IV E"), .lpm_type("dcfifo"),
        .lpm_width(48), .lpm_numwords(256), .lpm_widthu(8), .lpm_showahead("ON"),
        .overflow_checking("ON"), .underflow_checking("ON"), .use_eab("ON"),
        .rdsync_delaypipe(4), .wrsync_delaypipe(4)
    ) resps (
        .data(resp_d), .wrclk(clk), .wrreq(resp_wr), .wrusedw(r_wrusedw), .wrfull(),
        .q(rq), .rdclk(lclk), .rdreq(rpop), .rdempty(rempty),
        .aclr(1'b0), .rdfull(), .rdusedw(), .wrempty()
    );
    assign resp_room = r_wrusedw < 8'd240;
endmodule
