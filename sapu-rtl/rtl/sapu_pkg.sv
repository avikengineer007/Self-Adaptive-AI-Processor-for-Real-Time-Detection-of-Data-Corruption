// SAPU RTL Package: Global parameters and enumerated types.
package sapu_pkg;

    parameter int N              = 8;
    parameter int DATA_W         = 8;
    parameter int ACC_W          = 32;
    parameter int CHK_W          = 40;
    parameter int K_MAX          = 64;
    parameter int SUM_IN_W       = 16;
    parameter int PARALLEL_CHECK = 1;

    typedef enum logic [1:0] {
        PROT_L0_OFF    = 2'd0,
        PROT_L1_BOUNDS = 2'd1,
        PROT_L2_ABFT   = 2'd2,
        PROT_L3_DMR    = 2'd3
    } prot_level_t;

    typedef enum logic [1:0] {
        ABFT_CLEAN          = 2'd0,
        ABFT_CORRECTED      = 2'd1,
        ABFT_UNCORRECTABLE  = 2'd2,
        ABFT_CHECKSUM_FAULT = 2'd3
    } abft_status_t;

    typedef enum logic [1:0] {
        INJ_NONE   = 2'd0,
        INJ_FLIP   = 2'd1,
        INJ_STUCK0 = 2'd2,
        INJ_STUCK1 = 2'd3
    } inj_kind_t;

endpackage : sapu_pkg
