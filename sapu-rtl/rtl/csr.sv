// Control and Status Register (CSR) block with valid/ready bus.
module csr (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        csr_valid,
    input  logic        csr_write,
    input  logic [7:0]  csr_addr,
    input  logic [31:0] csr_wdata,
    output logic        csr_ready,
    output logic [31:0] csr_rdata,
    // Control outputs
    output logic        start_pulse,
    output logic        clear_counters,
    output logic [7:0]  k_len,
    output logic        energy_budget_en,
    output logic [1:0]  energy_max_level,
    output logic [1:0]  floor_level,
    output logic [1:0]  ceiling_level,
    output logic [3:0]  decay_shift,
    output logic        static_mode_en,
    output logic [1:0]  static_level,
    output logic [15:0] escalate_thresh,
    output logic [15:0] hysteresis,
    output logic [15:0] deescalate_clean_target,
    output logic signed [31:0] bounds_lo,
    output logic signed [31:0] bounds_hi,
    // Injector config outputs
    output logic        inj_enable,
    output logic [4:0]  inj_row,
    output logic [4:0]  inj_col,
    output logic [7:0]  inj_cycle,
    output logic [1:0]  inj_kind,
    output logic        inj_stream_en,
    output logic [31:0] inj_mask,
    // Status inputs
    input  logic        busy,
    input  logic        done_sticky,
    input  logic [1:0]  current_level,
    input  logic [1:0]  last_abft_status,
    input  logic        bounds_sticky,
    input  logic [31:0] cnt_clean,
    input  logic [31:0] cnt_corrected,
    input  logic [31:0] cnt_uncorrectable,
    input  logic [31:0] cnt_checksum_fault,
    input  logic [31:0] cnt_recompute,
    input  logic [31:0] cnt_bounds_clip,
    input  logic [15:0] fault_est,
    input  logic [3:0]  last_fault_row,
    input  logic [3:0]  last_fault_col,
    input  logic [31:0] total_cycles
);
    assign csr_ready = 1'b1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            start_pulse             <= 1'b0;
            clear_counters          <= 1'b0;
            k_len                   <= 8'd8;
            energy_budget_en        <= 1'b0;
            energy_max_level        <= 2'd3;
            floor_level             <= 2'd1;
            ceiling_level           <= 2'd3;
            decay_shift             <= 4'd3;
            static_mode_en          <= 1'b0;
            static_level            <= 2'd2;
            escalate_thresh         <= 16'd300;
            hysteresis              <= 16'd100;
            deescalate_clean_target <= 16'd8;
            bounds_lo               <= -32'sd100000;
            bounds_hi               <= 32'sd100000;
            inj_enable              <= 1'b0;
            inj_row                 <= 5'd0;
            inj_col                 <= 5'd0;
            inj_cycle               <= 8'd0;
            inj_kind                <= 2'd0;
            inj_stream_en           <= 1'b0;
            inj_mask                <= 32'd0;
        end else begin
            start_pulse    <= 1'b0;
            clear_counters <= 1'b0;
            if (csr_valid && csr_write) begin
                case (csr_addr)
                    8'h00: begin
                        start_pulse      <= csr_wdata[0];
                        clear_counters   <= csr_wdata[1];
                        k_len            <= csr_wdata[9:2];
                        energy_budget_en <= csr_wdata[10];
                        energy_max_level <= csr_wdata[12:11];
                    end
                    8'h08: begin
                        floor_level    <= csr_wdata[1:0];
                        ceiling_level  <= csr_wdata[3:2];
                        decay_shift    <= csr_wdata[7:4];
                        static_mode_en <= csr_wdata[8];
                        static_level   <= csr_wdata[10:9];
                    end
                    8'h0C: escalate_thresh         <= csr_wdata[15:0];
                    8'h10: hysteresis              <= csr_wdata[15:0];
                    8'h14: deescalate_clean_target <= csr_wdata[15:0];
                    8'h18: bounds_lo               <= $signed(csr_wdata);
                    8'h1C: bounds_hi               <= $signed(csr_wdata);
                    8'h3C: begin
                        inj_enable    <= csr_wdata[0];
                        inj_row       <= csr_wdata[5:1];
                        inj_col       <= csr_wdata[10:6];
                        inj_cycle     <= csr_wdata[18:11];
                        inj_kind      <= csr_wdata[20:19];
                        inj_stream_en <= csr_wdata[21];
                    end
                    8'h40: inj_mask <= csr_wdata;
                    default: ;
                endcase
            end
        end
    end

    always_comb begin
        csr_rdata = 32'd0;
        case (csr_addr)
            8'h00: csr_rdata = {19'd0, energy_max_level, energy_budget_en, k_len, 2'b00};
            8'h04: csr_rdata = {25'd0, bounds_sticky, last_abft_status, current_level, done_sticky, busy};
            8'h08: csr_rdata = {21'd0, static_level, static_mode_en, decay_shift, ceiling_level, floor_level};
            8'h0C: csr_rdata = {16'd0, escalate_thresh};
            8'h10: csr_rdata = {16'd0, hysteresis};
            8'h14: csr_rdata = {16'd0, deescalate_clean_target};
            8'h18: csr_rdata = bounds_lo;
            8'h1C: csr_rdata = bounds_hi;
            8'h20: csr_rdata = cnt_clean;
            8'h24: csr_rdata = cnt_corrected;
            8'h28: csr_rdata = cnt_uncorrectable;
            8'h2C: csr_rdata = cnt_checksum_fault;
            8'h30: csr_rdata = cnt_recompute;
            8'h34: csr_rdata = cnt_bounds_clip;
            8'h38: csr_rdata = {8'd0, last_fault_col, last_fault_row, fault_est};
            8'h3C: csr_rdata = {10'd0, inj_stream_en, inj_kind, inj_cycle, inj_col, inj_row, inj_enable};
            8'h40: csr_rdata = inj_mask;
            8'h44: csr_rdata = total_cycles;
            default: csr_rdata = 32'd0;
        endcase
    end

endmodule : csr
