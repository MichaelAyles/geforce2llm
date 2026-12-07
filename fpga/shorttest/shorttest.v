// Carrier short test for the DE0-Nano, run with the carrier fitted but unpowered (USB only).
//
// Every GPIO header pin sits tri-stated with the weak pull-up on (the same state as during configuration).
// The PC drives one pin at a time over JTAG (In-System Sources and Probes, instance "SHRT") and reads all
// 72 header signal pins back, so a pin that follows another one is shorted to it.
//
//   source[8]   enable
//   source[7]   level: 0 = drive low (any pin), 1 = drive high (the host only does this on the DBG LED pins)
//   source[6:0] pin index: 0..33 = GPIO_0[0..33], 34..67 = GPIO_1[0..33]
//   probe[71:0] = {GPIO_1_IN1, GPIO_1_IN0, GPIO_0_IN1, GPIO_0_IN0, GPIO_1[33:0], GPIO_0[33:0]}
//
// LED[7:0] on the Nano shows the selected index while a pin is driven, all off otherwise.
module shorttest (
    input  wire        CLOCK_50,
    inout  wire [33:0] GPIO_0,
    inout  wire [33:0] GPIO_1,
    input  wire [1:0]  GPIO_0_IN,
    input  wire [1:0]  GPIO_1_IN,
    output wire [7:0]  LED
);
    wire [8:0] src;
    wire [67:0] io = {GPIO_1, GPIO_0};

    // two-flop sync on the readback; the host reads well after it settles anyway
    reg [71:0] s0 = 0, s1 = 0;
    always @(posedge CLOCK_50) begin
        s0 <= {GPIO_1_IN, GPIO_0_IN, io};
        s1 <= s0;
    end

    genvar i;
    generate
        for (i = 0; i < 34; i = i + 1) begin : drv
            assign GPIO_0[i] = (src[8] && src[6:0] == i)      ? src[7] : 1'bz;
            assign GPIO_1[i] = (src[8] && src[6:0] == i + 34) ? src[7] : 1'bz;
        end
    endgenerate

    assign LED = src[8] ? {1'b0, src[6:0]} : 8'h00;

    altsource_probe #(
        .sld_auto_instance_index ("YES"),
        .sld_instance_index      (0),
        .instance_id             ("SHRT"),
        .probe_width             (72),
        .source_width            (9),
        .source_initial_value    ("0"),
        .enable_metastability    ("NO")
    ) sp (
        .probe  (s1),
        .source (src)
    );
endmodule
