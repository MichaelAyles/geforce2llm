// Larsen scanner for the DE0-Nano's eight user LEDs: a toolchain and JTAG smoke test.
//
// One bright "eye" sweeps LED0..LED7 and back, leaving a fading tail (8-bit PWM per LED).
//   KEY0 (press): cycle sweep speed, 4 steps
//   KEY1 (press): tail on / off
// Both keys are active low with board pull-ups; they are synchronised and debounced at 1 kHz.
//
// Clock: CLOCK_50 (50 MHz). No reset pin: registers have power-up values.

module larsen #(
    parameter integer CLK_HZ = 50_000_000
) (
    input  wire       CLOCK_50,
    input  wire [1:0] KEY,
    output reg  [7:0] LED
);
    // ---------------------------------------------------------------- 1 kHz tick
    localparam integer MS_DIV = CLK_HZ / 1000;
    reg [$clog2(MS_DIV)-1:0] ms_cnt = 0;
    reg ms_tick = 1'b0;
    always @(posedge CLOCK_50) begin
        ms_tick <= (ms_cnt == MS_DIV - 1);
        ms_cnt  <= (ms_cnt == MS_DIV - 1) ? {$clog2(MS_DIV){1'b0}} : ms_cnt + 1'b1;
    end

    // ---------------------------------------------------------------- keys: sync, debounce, press edge
    reg [1:0] key_s0 = 2'b11, key_s1 = 2'b11;
    always @(posedge CLOCK_50) begin
        key_s0 <= KEY;
        key_s1 <= key_s0;
    end

    reg [1:0] key_db = 2'b11;          // debounced level (1 = released)
    reg [4:0] db_cnt [0:1];            // ms the raw level has differed from key_db
    reg [1:0] pressed = 2'b00;         // one-cycle pulse on press
    initial begin db_cnt[0] = 0; db_cnt[1] = 0; end
    integer k;
    always @(posedge CLOCK_50) begin
        pressed <= 2'b00;
        if (ms_tick)
            for (k = 0; k < 2; k = k + 1) begin
                if (key_s1[k] == key_db[k])
                    db_cnt[k] <= 0;
                else if (db_cnt[k] == 5'd20) begin   // stable for 20 ms
                    key_db[k]  <= key_s1[k];
                    db_cnt[k]  <= 0;
                    pressed[k] <= ~key_s1[k];        // released -> pressed
                end else
                    db_cnt[k] <= db_cnt[k] + 1'b1;
            end
    end

    // ---------------------------------------------------------------- controls
    reg [1:0] speed = 2'd1;            // 0 slow .. 3 fast
    reg       tail  = 1'b1;
    always @(posedge CLOCK_50) begin
        if (pressed[0]) speed <= speed + 1'b1;
        if (pressed[1]) tail  <= ~tail;
    end

    reg [7:0] step_ms;
    always @(*)
        case (speed)
            2'd0: step_ms = 8'd160;
            2'd1: step_ms = 8'd90;
            2'd2: step_ms = 8'd55;
            default: step_ms = 8'd30;
        endcase

    // ---------------------------------------------------------------- eye position, bouncing 0..7
    reg [7:0] step_cnt = 0;
    reg [2:0] pos = 3'd0;
    reg       dir = 1'b0;              // 0 = towards LED7
    always @(posedge CLOCK_50) begin
        if (ms_tick) begin
            if (step_cnt >= step_ms - 1) begin
                step_cnt <= 0;
                if (!dir) begin
                    if (pos == 3'd7) begin dir <= 1'b1; pos <= 3'd6; end
                    else pos <= pos + 1'b1;
                end else begin
                    if (pos == 3'd0) begin dir <= 1'b0; pos <= 3'd1; end
                    else pos <= pos - 1'b1;
                end
            end else
                step_cnt <= step_cnt + 1'b1;
        end
    end

    // ---------------------------------------------------------------- brightness: eye at full, tail decays
    // Every 8 ms each LED loses 1/4 of its brightness, so the tail fades over ~3 steps.
    reg [7:0] bright [0:7];
    reg [2:0] decay_cnt = 0;
    integer i;
    initial for (i = 0; i < 8; i = i + 1) bright[i] = 8'd0;
    always @(posedge CLOCK_50) begin
        if (ms_tick) decay_cnt <= decay_cnt + 1'b1;
        for (i = 0; i < 8; i = i + 1) begin
            if (i == pos)
                bright[i] <= 8'd255;
            else if (!tail)
                bright[i] <= 8'd0;
            else if (ms_tick && decay_cnt == 3'd7)
                bright[i] <= bright[i] - (bright[i] >> 2) - (bright[i] != 0 && bright[i] < 8'd4);
        end
    end

    // ---------------------------------------------------------------- PWM, ~195 kHz; perceptual-ish curve
    reg [7:0] pwm = 0;
    always @(posedge CLOCK_50) begin
        pwm <= pwm + 1'b1;
        for (i = 0; i < 8; i = i + 1)
            LED[i] <= ({8'd0, pwm} < ((bright[i] * bright[i]) >> 8));   // square law: dim tail looks dim
    end
endmodule
