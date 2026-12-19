// Adaptive Protection Controller with shift-based EWMA fault-rate estimator.
module adaptive_ctrl (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        clear_counters,
    input  logic        tile_done,
    input  logic [1:0]  abft_status,
    input  logic        bounds_flagged,
    input  logic        dmr_mismatch,
    input  logic        recompute_happened,
    input  logic [3:0]  fault_row_in,
    input  logic [3:0]  fault_col_in,
    // CSR configuration
    input  logic        static_mode_en,
    input  logic [1:0]  static_level,
    input  logic [1:0]  floor_level,
    input  logic [1:0]  ceiling_level,
    input  logic [3:0]  decay_shift,
    input  logic [15:0] escalate_thresh,
    input  logic [15:0] hysteresis,
    input  logic [15:0] deescalate_clean_target,
    input  logic        energy_budget_en,
    input  logic [1:0]  energy_max_level,
    // Outputs
    output logic [1:0]  current_level,
    output logic [15:0] fault_est,
    output logic [31:0] cnt_clean,
    output logic [31:0] cnt_corrected,
    output logic [31:0] cnt_uncorrectable,
    output logic [31:0] cnt_checksum_fault,
    output logic [31:0] cnt_recompute,
    output logic [3:0]  last_fault_row,
    output logic [3:0]  last_fault_col
);
    import sapu_pkg::*;

    logic [15:0] consec_clean;
    logic [1:0]  eff_ceiling;
    logic [1:0]  fsm_level;

    always_comb begin
        eff_ceiling = ceiling_level;
        if (energy_budget_en && (energy_max_level < ceiling_level)) begin
            eff_ceiling = energy_max_level;
        end
        if (eff_ceiling < floor_level) begin
            eff_ceiling = floor_level;
        end
    end

    assign current_level = static_mode_en ? static_level : fsm_level;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fsm_level          <= PROT_L1_BOUNDS;
            fault_est          <= 16'd0;
            consec_clean       <= 16'd0;
            cnt_clean          <= 32'd0;
            cnt_corrected      <= 32'd0;
            cnt_uncorrectable  <= 32'd0;
            cnt_checksum_fault <= 32'd0;
            cnt_recompute      <= 32'd0;
            last_fault_row     <= 4'd0;
            last_fault_col     <= 4'd0;
        end else if (clear_counters) begin
            fsm_level          <= floor_level;
            fault_est          <= 16'd0;
            consec_clean       <= 16'd0;
            cnt_clean          <= 32'd0;
            cnt_corrected      <= 32'd0;
            cnt_uncorrectable  <= 32'd0;
            cnt_checksum_fault <= 32'd0;
            cnt_recompute      <= 32'd0;
            last_fault_row     <= 4'd0;
            last_fault_col     <= 4'd0;
        end else if (tile_done) begin
            logic        detected;
            logic [15:0] decayed;
            logic [16:0] next_est;
            logic [15:0] deesc_thresh;

            detected = (abft_status != ABFT_CLEAN) || bounds_flagged || dmr_mismatch;

            // Update event counters
            if (!detected) begin
                cnt_clean <= cnt_clean + 32'd1;
            end else begin
                last_fault_row <= fault_row_in;
                last_fault_col <= fault_col_in;
            end

            if (abft_status == ABFT_CORRECTED) begin
                cnt_corrected <= cnt_corrected + 32'd1;
            end else if (abft_status == ABFT_UNCORRECTABLE) begin
                cnt_uncorrectable <= cnt_uncorrectable + 32'd1;
            end else if (abft_status == ABFT_CHECKSUM_FAULT) begin
                cnt_checksum_fault <= cnt_checksum_fault + 32'd1;
            end

            if (recompute_happened) begin
                cnt_recompute <= cnt_recompute + 32'd1;
            end

            // Shift-based exponential decay + saturating increment
            decayed = fault_est - (fault_est >> decay_shift);
            if (detected) begin
                next_est     = {1'b0, decayed} + 17'd256;
                consec_clean <= 16'd0;
            end else begin
                next_est     = {1'b0, decayed};
                consec_clean <= (consec_clean == 16'hFFFF) ? 16'hFFFF : (consec_clean + 16'd1);
            end

            if (next_est > 17'h0FFFF) begin
                fault_est <= 16'hFFFF;
            end else begin
                fault_est <= next_est[15:0];
            end

            // Level transitions with hysteresis, floor, and ceiling
            deesc_thresh = (escalate_thresh > hysteresis) ? (escalate_thresh - hysteresis) : 16'd0;

            if ((next_est[15:0] >= escalate_thresh) && (fsm_level < eff_ceiling)) begin
                fsm_level    <= fsm_level + 2'd1;
                consec_clean <= 16'd0;
            end else if (!detected &&
                         ((consec_clean + 16'd1) >= deescalate_clean_target) &&
                         (next_est[15:0] <= deesc_thresh) &&
                         (fsm_level > floor_level)) begin
                fsm_level    <= fsm_level - 2'd1;
                consec_clean <= 16'd0;
            end else if (fsm_level > eff_ceiling) begin
                fsm_level <= eff_ceiling;
            end else if (fsm_level < floor_level) begin
                fsm_level <= floor_level;
            end
        end else begin
            // Enforce floor/ceiling even between tiles
            if (fsm_level > eff_ceiling) begin
                fsm_level <= eff_ceiling;
            end else if (fsm_level < floor_level) begin
                fsm_level <= floor_level;
            end
        end
    end

endmodule : adaptive_ctrl
