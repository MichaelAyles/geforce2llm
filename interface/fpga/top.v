// geforce2llm interface, bring-up build: a PCI host for the GeForce2 MX, driven from the PC over JTAG.
//
// Power and reset follow spec section 8:
//   - nothing is driven toward the card (clock, GNT#, bus) until CARD_PGOOD has been high for 10 ms
//   - AGP_RST_N is held low (also by its 1k pull-down) for 200 ms after that, with the clock running
//   - "ready" comes 2^25 clocks (~1 s) after reset is released; the host waits for it before config cycles
//   - the host can hold the card in reset (source bit 73)
//
// Host link: a Virtual JTAG node (jtag_link.v, used by interface/host/agp.py).
//   source (IR 3, 74 bits): [31:0] wdata  [63:32] addr  [67:64] be_n  [71:68] cmd  [72] go toggle  [73] hold reset
//   stream (IR 1): 72-bit records {cmd, be_n, addr, wdata}, queued and run back to back by the executor below;
//                  command 0 (interrupt acknowledge, never used here) is padding and is skipped
//   probe  (IR 2, 256 bits):
//     [31:0] rdata  [34:32] status  [38:35] devsel_at  [46:39] waits  [47] done toggle (host transactions only)
//     [48] busy  [49] pgood  [50] reset released  [51] ready  [52] INTA#  [53] REQ#  [54] read parity ok
//     [55] PLL locked  [56] PERR#  [57] SERR#  [63:58] build id  [79:64] retries of the last transaction
//     [95:80] streamed records executed  [111:96] streamed records that ended in a bus error
//     [112] stream FIFO empty  [113] executor idle  [114] stream FIFO overflowed (sticky)
//     [199:128] the last streamed record the executor ran
//     [215:200] Teensy frames accepted  [231:216] Teensy frames rejected  [239:232] response sequence
//     [240] Teensy record FIFO overflowed (sticky)  [241] Teensy record FIFO empty
//     [249:242] J3 as the link sees it: {READY out, DIR, VALID, CLK, D[3:0]} (wiring test, host/teensy.py wiretest)
//
// Teensy link (teensy_link.v) on J3 / DBG0-7: frames carry the same records into a second FIFO; reads (and
// records flagged "respond") come back as responses. The executor serves the JTAG stream, then a pending host
// transaction, then Teensy records. The carrier's debug LEDs now show link traffic; the status lights are on
// the Nano's LEDs only.
module top (
    input  wire        CLOCK_50,
    output wire [7:0]  LED,
    input  wire        CARD_PGOOD,
    output wire        AGP_CLK,
    output wire        AGP_RST_N,
    output wire        AGP_GNT_N,
    input  wire        AGP_REQ_N,
    input  wire        AGP_INTA_N,
    inout  wire [31:0] AGP_AD,
    inout  wire [3:0]  AGP_CBE_N,
    inout  wire        AGP_PAR,
    inout  wire        AGP_FRAME_N,
    inout  wire        AGP_IRDY_N,
    input  wire        AGP_TRDY_N,
    input  wire        AGP_DEVSEL_N,
    input  wire        AGP_STOP_N,
    input  wire        AGP_PERR_N,
    input  wire        AGP_SERR_N,
    inout  wire [7:0]  DBG
);
    localparam [5:0] BUILD_ID = 6'd6;

    // ---------------------------------------------------------------- clocks: 33.33 MHz logic, forwarded clock 2 ns ahead
    wire [4:0] pll_clk;
    wire       locked;
    altpll #(
        .operation_mode("NORMAL"), .intended_device_family("Cyclone IV E"), .lpm_type("altpll"),
        .inclk0_input_frequency(20000), .pll_type("AUTO"), .width_clock(5),
        .clk0_multiply_by(2), .clk0_divide_by(3), .clk0_duty_cycle(50), .clk0_phase_shift("0"),
        .clk1_multiply_by(2), .clk1_divide_by(3), .clk1_duty_cycle(50), .clk1_phase_shift("28000"),
        .clk2_multiply_by(8), .clk2_divide_by(3), .clk2_duty_cycle(50), .clk2_phase_shift("0"),
        .port_clk0("PORT_USED"), .port_clk1("PORT_USED"), .port_clk2("PORT_USED"), .port_inclk0("PORT_USED"), .port_locked("PORT_USED")
    ) pll (.inclk({1'b0, CLOCK_50}), .clk(pll_clk), .locked(locked));
    wire clk = pll_clk[0];
    wire lclk = pll_clk[2];      // 133.33 MHz: Teensy link sampling

    // ---------------------------------------------------------------- power good and reset sequencing
    reg [2:0]  pg_s = 0;
    always @(posedge clk) pg_s <= {pg_s[1:0], CARD_PGOOD};
    wire pg_raw = pg_s[2] & locked;

    localparam integer T10MS  = 333_333;       // 10 ms at 33.33 MHz
    localparam integer T200MS = 6_666_667;     // 200 ms
    localparam integer TREADY = 33_554_432;    // 2^25 clocks
    reg [18:0] pg_cnt = 0;
    reg        pg_ok = 1'b0;
    always @(posedge clk)
        if (!pg_raw) begin pg_cnt <= 0; pg_ok <= 1'b0; end
        else if (pg_cnt == T10MS) pg_ok <= 1'b1;
        else pg_cnt <= pg_cnt + 1'b1;

    wire [73:0] src;
    reg  [2:0]  go_s = 0;
    always @(posedge clk) go_s <= {go_s[1:0], src[72]};
    wire go = go_s[2] ^ go_s[1];
    reg  [1:0]  hold_s = 2'b11;
    always @(posedge clk) hold_s <= {hold_s[0], src[73]};
    wire hold = hold_s[1];

    reg [25:0] rst_cnt = 0;
    reg        rst_rel = 1'b0, ready = 1'b0;
    always @(posedge clk)
        if (!pg_ok || hold) begin rst_cnt <= 0; rst_rel <= 1'b0; ready <= 1'b0; end
        else if (!rst_rel) begin
            if (rst_cnt == T200MS) begin rst_rel <= 1'b1; rst_cnt <= 0; end
            else rst_cnt <= rst_cnt + 1'b1;
        end else if (!ready) begin
            if (rst_cnt == TREADY) ready <= 1'b1;
            else rst_cnt <= rst_cnt + 1'b1;
        end

    // RST#: driven low always (never above an unpowered card's rail), driven high only once released
    reg rst_q = 1'b0;
    always @(posedge clk) rst_q <= rst_rel;
    assign AGP_RST_N = rst_q;
    // GNT#: the FPGA is the only master; drive it high only while the card is powered (pull-up does the rest)
    assign AGP_GNT_N = pg_ok ? 1'b1 : 1'bz;

    // forwarded clock through a DDIO output register, stopped low unless the card is powered
    reg clk_en = 1'b0;
    always @(posedge pll_clk[1]) clk_en <= pg_ok;
    altddio_out #(.width(1), .intended_device_family("Cyclone IV E"), .lpm_type("altddio_out"))
        clk_fwd (.datain_h(clk_en), .datain_l(1'b0), .outclock(pll_clk[1]), .dataout(AGP_CLK),
                 .aclr(1'b0), .aset(1'b0), .oe(1'b1), .outclocken(1'b1), .sclr(1'b0), .sset(1'b0), .oe_out());

    // ---------------------------------------------------------------- host link
    wire [255:0] probe;
    wire [71:0]  rec_q;
    wire         rec_empty, ovf_tck;
    reg          rec_rdreq = 1'b0;
    jtag_link link (.clk(clk), .src(src), .probe(probe_q), .rec_rdreq(rec_rdreq), .rec_q(rec_q),
                    .rec_empty(rec_empty), .overflow(ovf_tck));
    reg [1:0] ovf_s = 0;
    always @(posedge clk) ovf_s <= {ovf_s[0], ovf_tck};

    // ---------------------------------------------------------------- executor: host transactions and streamed records
    wire        busy, done, rpar_ok;
    wire [2:0]  status;
    wire [31:0] rdata;
    wire [3:0]  devsel_at;
    wire [7:0]  waits;
    wire [15:0] retries;
    reg  [71:0] ex_rec = 0;
    reg         ex_busy = 1'b0, ex_go = 1'b0, host_go = 1'b0, host_pend = 1'b0, host_active = 1'b0;
    reg  [1:0]  rd_pend = 0;     // FIFO read in flight: q is valid two clocks after rdreq is raised
    reg         rd_t = 1'b0;     // ... from the Teensy FIFO
    reg         ex_t = 1'b0, ex_resp = 1'b0;   // record being run came from the Teensy / wants a response
    reg         t_rdreq = 1'b0, resp_wr = 1'b0;
    reg  [47:0] resp_d = 0;
    reg  [7:0]  resp_seq = 0;
    wire [75:0] t_q;
    wire        t_empty, t_room;
    reg  [15:0] ex_cnt = 0, ex_err = 0;
    reg         done_t = 1'b0;
    wire        idle = !busy && !ex_busy && !host_active && rd_pend == 0 && !rec_rdreq && !t_rdreq && !ex_go && !host_go;
    wire [71:0] nq = rd_t ? t_q[71:0] : rec_q;
    always @(posedge clk) begin
        rec_rdreq <= 1'b0; t_rdreq <= 1'b0; ex_go <= 1'b0; host_go <= 1'b0; resp_wr <= 1'b0;
        rd_pend <= {rd_pend[0], rec_rdreq | t_rdreq};
        if (go) host_pend <= 1'b1;
        if (rd_pend[1]) begin
            ex_rec <= nq;
            ex_t <= rd_t;
            ex_resp <= rd_t && (t_q[72] || !nq[68]);   // Teensy reads (even commands) and flagged records answer
            if (nq[71:68] == 4'd0) begin                // command 0: padding / ping, counted but not run
                ex_cnt <= ex_cnt + 1'b1;
                if (rd_t && t_q[72]) begin              // ping: answers with the executor counters
                    resp_wr <= 1'b1; resp_d <= {resp_seq, 4'h5, 4'd0, ex_err, ex_cnt}; resp_seq <= resp_seq + 1'b1;
                end
            end else begin ex_go <= 1'b1; ex_busy <= 1'b1; end
        end else if (idle && rst_rel) begin
            // a host transaction waits for the JTAG stream to drain (the host flushes before reading anyway)
            if (!rec_empty) begin rec_rdreq <= 1'b1; rd_t <= 1'b0; end
            else if (host_pend) begin host_go <= 1'b1; host_pend <= 1'b0; host_active <= 1'b1; end
            else if (!t_empty && t_room) begin t_rdreq <= 1'b1; rd_t <= 1'b1; end
        end
        if (done) begin
            if (ex_busy) begin
                ex_busy <= 1'b0; ex_cnt <= ex_cnt + 1'b1;
                if (status != 3'd0) ex_err <= ex_err + 1'b1;
                if (ex_resp) begin
                    resp_wr <= 1'b1; resp_d <= {resp_seq, 4'h5, 1'b0, status, rdata}; resp_seq <= resp_seq + 1'b1;
                end
            end else begin
                host_active <= 1'b0; done_t <= ~done_t;
            end
        end
        if (!pg_ok) begin ex_busy <= 1'b0; host_active <= 1'b0; host_pend <= 1'b0; end
    end
    wire [71:0] f = ex_busy ? ex_rec : src[71:0];
    pci_host m (
        .clk(clk), .bus_en(pg_ok), .go(ex_go | host_go),
        .cmd(f[71:68]), .addr(f[63:32]), .be_n(f[67:64]), .wdata(f[31:0]),
        .busy(busy), .done(done), .status(status), .rdata(rdata), .rpar_ok(rpar_ok),
        .devsel_at(devsel_at), .waits(waits), .retries(retries),
        .AD(AGP_AD), .CBE_N(AGP_CBE_N), .PAR(AGP_PAR), .FRAME_N(AGP_FRAME_N), .IRDY_N(AGP_IRDY_N),
        .TRDY_N(AGP_TRDY_N), .DEVSEL_N(AGP_DEVSEL_N), .STOP_N(AGP_STOP_N)
    );

    // ---------------------------------------------------------------- Teensy link on J3
    wire [3:0]  t_dout;
    wire        t_oe, t_ready, t_ovf;
    wire [15:0] t_ok, t_bad;
    wire [7:0]  t_pins;
    teensy_link tl (
        .lclk(lclk), .clk(clk), .d_in(DBG[3:0]), .dir_in(DBG[4]), .valid_in(DBG[5]), .clk_in(DBG[6]),
        .d_out(t_dout), .d_oe(t_oe), .ready_out(t_ready),
        .rec_rdreq(t_rdreq), .rec_q(t_q), .rec_empty(t_empty),
        .resp_wr(resp_wr), .resp_d(resp_d), .resp_room(t_room),
        .n_ok(t_ok), .n_bad(t_bad), .ovf(t_ovf), .pins(t_pins)
    );
    assign DBG[3:0] = t_oe ? t_dout : 4'bzzzz;
    assign DBG[6:4] = 3'bzzz;
    assign DBG[7]   = t_ready;
    reg [40:0] t_s1 = 0, t_s2 = 0;               // display only (multi-bit, not coherent mid-update)
    always @(posedge clk) begin t_s1 <= {t_pins, t_ovf, t_bad, t_ok}; t_s2 <= t_s1; end

    assign probe = {6'd0, t_s2[40:33], t_empty, t_s2[32], resp_seq, t_s2[31:16], t_s2[15:0], ex_rec, 13'd0, ovf_s[1], !ex_busy && rd_pend == 0, rec_empty, ex_err, ex_cnt,
                    retries, BUILD_ID, ~AGP_SERR_N, ~AGP_PERR_N, locked, rpar_ok, ~AGP_REQ_N, ~AGP_INTA_N,
                    ready, rst_rel, pg_ok, busy, done_t, waits, devsel_at, status, rdata};
    reg [255:0] probe_q = 0;
    always @(posedge clk) probe_q <= probe;

    // ---------------------------------------------------------------- lights
    reg [24:0] hb = 0;
    always @(posedge clk) hb <= hb + 1'b1;
    // Nano LEDs: pgood, reset released, ready, busy, last status ok, INTA#, REQ#, heartbeat
    assign LED = {hb[24], ~AGP_REQ_N, ~AGP_INTA_N, status == 3'd0, busy, ready, rst_rel, pg_ok};
endmodule
