/**
 * @file CBS.v
 * @brief 层间复用的卷积、融合 BN 与 SiLU 顶层。
 *
 * @details 输入握手接收整层配置，输出握手提交一个 DDR 写请求。
 * 写回 FIFO 可在写入前读取并累加同尺度、同布局的跳连特征。
 * 权重搬运、权重 BRAM 读取和 DDR 访问接口直接连接 Conv。
 * 最后一笔写应答到达时产生 layer_done，写入须已对后续读取可见。
 * @pre CBS 层的权重和偏置已融合 BN，原始卷积尺度为 Fin+Fw，进入 SiLU 前转换为 SUM_FRAC。
 * @pre 本方案 SUM_FRAC=14，目标特征小数位由层配置提供。
 */
module CBS #(
    /**
     * @name 卷积并行度与位宽
     * @{
     */
    parameter integer PE_IN        = 8,
    parameter integer PE_OUT       = 8,
    parameter integer DATA_WIDTH   = 8,
    parameter integer WEIGHT_WIDTH = 8,
    parameter integer BIAS_WIDTH   = 32,
    parameter integer SUM_WIDTH    = 40,
    /** @} */

    /**
     * @name 层配置与地址位宽
     * @{
     */
    parameter integer DIM_WIDTH  = 16,
    parameter integer K_WIDTH    = 3,
    parameter integer ADDR_WIDTH = 32,
    /** @} */

    /**
     * @name SiLU 定点格式与 Sigmoid ROM
     * @{
     */
    parameter integer SUM_FRAC       = 14,
    parameter integer OUT_WIDTH      = 8,
    parameter integer MAG_ADDR_WIDTH = 8,
    parameter integer LUT_ADDR_FRAC  = 5,
    parameter integer SIG_FRAC       = 15,
    parameter ROM_FILE               = "sigmoid_lut.mem"
    /** @} */
)(
    /**
     * @name 层配置与完成信号
     * @{
     */
    input  wire                  clk, rstn,
    input  wire                  I_data_valid,
    output wire                  I_data_ready,
    input  wire [DIM_WIDTH-1:0]  cfg_cin, cfg_cout,
    input  wire [DIM_WIDTH-1:0]  cfg_in_w, cfg_in_h, cfg_out_w, cfg_out_h,
    input  wire [K_WIDTH-1:0]    cfg_kernel_size, cfg_stride, cfg_padding,
    input  wire [ADDR_WIDTH-1:0] cfg_x_base, cfg_wt_base, cfg_bias_base,
    input wire [ADDR_WIDTH-1:0] cfg_wfrac_base,
    input wire [4:0] cfg_in_frac, cfg_out_frac,
    input  wire [ADDR_WIDTH-1:0] cfg_ps_base0, cfg_ps_base1, cfg_dst_base,
    input  wire                  cfg_add_skip,
    input  wire                  cfg_bypass_silu, ///< Detect 层直接重定标卷积结果
    input  wire [ADDR_WIDTH-1:0] cfg_skip_base,
    output wire                  layer_done,
    /** @} */

    /**
     * @name 权重搬运与 BRAM 读口
     * @{
     */
    output wire                                  tile_req_valid,
    input  wire                                  tile_req_ready,
    output wire [ADDR_WIDTH-1:0]                 tile_wt_addr, tile_bias_addr, tile_wfrac_addr,
    output wire [2*K_WIDTH-1:0]                   tile_taps,
    output wire                                  tile_load_bias,
    input  wire                                  tile_done_valid,
    output wire                                  tile_done_ready,
    input  wire [PE_OUT*BIAS_WIDTH-1:0]           tile_bias,
    input wire [PE_OUT*8-1:0] tile_wfrac,
    output wire                                  wt_rd_en,
    output wire [2*K_WIDTH-1:0]                   wt_rd_addr,
    input  wire [PE_OUT*PE_IN*WEIGHT_WIDTH-1:0]   wt_rd_data,
    /** @} */

    /**
     * @name DDR 输入特征读取
     * @{
     */
    output wire                        x_req_valid,
    input  wire                        x_req_ready,
    output wire [ADDR_WIDTH-1:0]       x_req_addr,
    input  wire                        x_rsp_valid,
    output wire                        x_rsp_ready,
    input  wire [PE_IN*DATA_WIDTH-1:0] x_rsp_data,
    /** @} */

    /**
     * @name DDR 部分和读写
     * @{
     */
    output wire                         ps_req_valid,
    input  wire                         ps_req_ready,
    output wire                         ps_req_write,
    output wire [ADDR_WIDTH-1:0]        ps_req_addr,
    output wire [PE_OUT*SUM_WIDTH-1:0]  ps_req_data,
    input  wire                         ps_rsp_valid,
    output wire                         ps_rsp_ready,
    input  wire [PE_OUT*SUM_WIDTH-1:0]  ps_rsp_data,
    /** @} */

    /**
     * @name DDR 跳连读取
     * @{
     */
    output wire                         skip_req_valid,
    input  wire                         skip_req_ready,
    output wire [ADDR_WIDTH-1:0]        skip_req_addr,
    input  wire                         skip_rsp_valid,
    output wire                         skip_rsp_ready,
    input  wire [PE_OUT*OUT_WIDTH-1:0]  skip_rsp_data,
    /** @} */

    /**
     * @name DDR 写请求及完成应答
     *
     * result_q 的最低位段对应组内第 0 路，尾组空闲通道写零。
     * @{
     */
    output wire                         O_data_valid,
    input  wire                         O_data_ready,
    output wire [PE_OUT*OUT_WIDTH-1:0]  result_q,
    output wire [ADDR_WIDTH-1:0]        O_wr_addr,
    input  wire                         wr_rsp_valid,
    output wire                         wr_rsp_ready
    /** @} */
);

    /**
     * @brief 卷积与并行激活的整组握手。
     *
     * pending 表示已有一组进入激活流水线，等待写回 FIFO 接收。
     * 各路 SiLU 的控制与数据值无关，共用输入有效和输出握手。
     */
    reg bypass_silu;
    reg [4:0] out_frac;
    reg norm_last;
    reg [PE_OUT-1:0] norm_keep;
    reg pending, layer_last;
    reg [PE_OUT-1:0] act_keep;

    wire wb_busy, wb_ready;
    wire conv_cfg_ready, conv_valid, conv_ready, conv_done;
    wire [PE_OUT*SUM_WIDTH-1:0] conv_q, norm_q;
    wire [PE_OUT*5-1:0] conv_acc_frac;
    wire [PE_OUT-1:0] norm_in_ready, norm_out_valid;
    wire norm_valid = &norm_out_valid;
    wire norm_ready;
    wire norm_fire = norm_valid && norm_ready;
    wire silu_fire = !bypass_silu && norm_fire;
    wire [PE_OUT-1:0]          conv_keep;
    wire [PE_OUT*OUT_WIDTH-1:0] act_q;
    wire [PE_OUT*OUT_WIDTH-1:0] logits_q;
    wire [PE_OUT-1:0]          silu_ready, silu_valid;

    assign I_data_ready = !wb_busy && conv_cfg_ready; ///< 最后一笔写完成后才接收下一层
    assign conv_ready = &norm_in_ready;
    assign norm_ready = bypass_silu ? wb_ready : !pending && (&silu_ready);
    wire conv_fire = conv_valid && conv_ready;
    wire act_valid = pending && (&silu_valid);
    wire act_fire  = act_valid && wb_ready;

    /**
     * @brief 层命令握手时锁存 Detect 的激活旁路选择。
     */
    always @(posedge clk) begin
        if (I_data_valid && I_data_ready) begin
            bypass_silu <= cfg_bypass_silu;
            out_frac <= cfg_out_frac;
        end
    end

    /**
     * @brief 实例化卷积引擎并连接其外部存储接口。
     */
    Conv #(
        .PE_IN        (PE_IN),
        .PE_OUT       (PE_OUT),
        .DATA_WIDTH   (DATA_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .BIAS_WIDTH   (BIAS_WIDTH),
        .SUM_WIDTH    (SUM_WIDTH),
        .DIM_WIDTH    (DIM_WIDTH),
        .K_WIDTH      (K_WIDTH),
        .ADDR_WIDTH   (ADDR_WIDTH)
    ) u_conv (
        .clk             (clk),
        .rstn            (rstn),
        .I_data_valid    (I_data_valid && !wb_busy),
        .I_data_ready    (conv_cfg_ready),
        .cfg_cin         (cfg_cin),
        .cfg_cout        (cfg_cout),
        .cfg_in_w        (cfg_in_w),
        .cfg_in_h        (cfg_in_h),
        .cfg_out_w       (cfg_out_w),
        .cfg_out_h       (cfg_out_h),
        .cfg_kernel_size (cfg_kernel_size),
        .cfg_stride      (cfg_stride),
        .cfg_padding     (cfg_padding),
        .cfg_x_base      (cfg_x_base),
        .cfg_wt_base     (cfg_wt_base),
        .cfg_bias_base   (cfg_bias_base),
        .cfg_wfrac_base(cfg_wfrac_base),
        .cfg_in_frac(cfg_in_frac),
        .cfg_ps_base0    (cfg_ps_base0),
        .cfg_ps_base1    (cfg_ps_base1),
        .cfg_dst_base    (cfg_dst_base),
        .layer_done      (conv_done),

        .tile_req_valid  (tile_req_valid),
        .tile_req_ready  (tile_req_ready),
        .tile_wt_addr    (tile_wt_addr),
        .tile_bias_addr  (tile_bias_addr),
        .tile_wfrac_addr(tile_wfrac_addr),
        .tile_taps       (tile_taps),
        .tile_load_bias  (tile_load_bias),
        .tile_done_valid (tile_done_valid),
        .tile_done_ready (tile_done_ready),
        .tile_bias       (tile_bias),
        .tile_wfrac(tile_wfrac),
        .wt_rd_en        (wt_rd_en),
        .wt_rd_addr      (wt_rd_addr),
        .wt_rd_data      (wt_rd_data),

        .x_req_valid     (x_req_valid),
        .x_req_ready     (x_req_ready),
        .x_req_addr      (x_req_addr),
        .x_rsp_valid     (x_rsp_valid),
        .x_rsp_ready     (x_rsp_ready),
        .x_rsp_data      (x_rsp_data),

        .ps_req_valid    (ps_req_valid),
        .ps_req_ready    (ps_req_ready),
        .ps_req_write    (ps_req_write),
        .ps_req_addr     (ps_req_addr),
        .ps_req_data     (ps_req_data),
        .ps_rsp_valid    (ps_rsp_valid),
        .ps_rsp_ready    (ps_rsp_ready),
        .ps_rsp_data     (ps_rsp_data),

        .O_data_valid    (conv_valid),
        .O_data_ready    (conv_ready),
        .result_q        (conv_q),
        .O_keep          (conv_keep),
        .O_acc_frac(conv_acc_frac),
        .O_x             (),
        .O_y             (),
        .O_ch_base       (),
        .O_dst_base      ()
    );

    /**
     * @brief 为每个输出通道实例化一路 SiLU。
     *
     * 各路使用相同参数和握手条件，输出按通道顺序打包。
     */
    genvar lane;
    generate
        for (lane = 0; lane < PE_OUT; lane = lane + 1) begin : GEN_SILU
            /** @brief 逐路把完整累加值归一化到 F14，阻塞时保持。 */
            wire signed [5:0] norm_shift =
                $signed({1'b0, conv_acc_frac[lane*5 +: 5]}) - SUM_FRAC;
            Requant #(.IN_WIDTH(SUM_WIDTH), .OUT_WIDTH(SUM_WIDTH)) u_norm (
                .clk(clk), .rstn(rstn),
                .data_in(conv_q[lane*SUM_WIDTH +: SUM_WIDTH]), .shift(norm_shift),
                .I_data_valid(conv_valid), .I_data_ready(norm_in_ready[lane]),
                .result_q(norm_q[lane*SUM_WIDTH +: SUM_WIDTH]),
                .O_data_valid(norm_out_valid[lane]), .O_data_ready(norm_ready)
            );
            SiLU #(
                .IN_WIDTH       (SUM_WIDTH),
                .IN_FRAC        (SUM_FRAC),
                .OUT_WIDTH      (OUT_WIDTH),
                .MAG_ADDR_WIDTH (MAG_ADDR_WIDTH),
                .LUT_ADDR_FRAC  (LUT_ADDR_FRAC),
                .SIG_FRAC       (SIG_FRAC),
                .ROM_FILE       (ROM_FILE)
            ) u_silu (
                .clk          (clk),
                .rstn         (rstn),
                .data_in      (norm_q[lane*SUM_WIDTH +: SUM_WIDTH]),
                .cfg_out_frac(out_frac),
                .I_data_valid (norm_valid && !pending && !bypass_silu),
                .I_data_ready (silu_ready[lane]),
                .result_q     (act_q[lane*OUT_WIDTH +: OUT_WIDTH]),
                .O_data_valid (silu_valid[lane]),
                .O_data_ready (act_fire) ///< 整组结果入队时消费本路数据
            );
        end
    endgenerate

    /**
     * @brief Detect 将 F14 结果按目标尺度舍入并饱和，保留原始 logits。
     */
    wire signed [5:0] head_shift = SUM_FRAC - $signed({1'b0, out_frac});
    genvar head_lane;
    generate
        for (head_lane = 0; head_lane < PE_OUT; head_lane = head_lane + 1) begin : GEN_LOGITS
            RoundShift #(.IN_WIDTH(SUM_WIDTH), .OUT_WIDTH(OUT_WIDTH)) u_head (
                .data_in(norm_q[head_lane*SUM_WIDTH +: SUM_WIDTH]),
                .shift(head_shift), .result_q(logits_q[head_lane*OUT_WIDTH +: OUT_WIDTH])
            );
        end
    endgenerate

    /** @brief 重定标寄存级与数据同拍保存尾组和层末信息。 */
    always @(posedge clk) begin
        if (conv_fire) begin
            norm_keep <= conv_keep;
            norm_last <= conv_done;
        end
    end

    /**
     * @brief 管理单组激活结果的占用状态。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            pending <= 1'b0;
        else if (silu_fire)
            pending <= 1'b1;
        else if (act_fire)
            pending <= 1'b0; ///< FIFO 已接收本组结果
    end

    /**
     * @brief 与卷积结果同拍锁存尾组掩码和层末标志。
     *
     * 本组结果等待下游接收期间，所有写回信息保持稳定。
     */
    always @(posedge clk) begin
        if (silu_fire) begin
            act_keep   <= norm_keep;
            layer_last <= norm_last; ///< 层末标志随激活结果入队
        end
    end

    /**
     * @brief 缓存激活结果，执行可选残差加法并写回 DDR。
     */
    cbs_writeback #(
        .LANES      (PE_OUT),
        .DATA_WIDTH (OUT_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) u_writeback (
        .clk           (clk),
        .rstn          (rstn),
        .layer_start   (I_data_valid && I_data_ready),
        .cfg_add_skip  (cfg_add_skip),
        .cfg_dst_base  (cfg_dst_base),
        .cfg_skip_base (cfg_skip_base),
        .busy          (wb_busy),
        .layer_done    (layer_done),

        .I_data_valid  (bypass_silu ? norm_valid : act_valid),
        .I_data_ready  (wb_ready),
        .I_data        (bypass_silu ? logits_q  : act_q),
        .I_keep        (bypass_silu ? norm_keep : act_keep),
        .I_last        (bypass_silu ? norm_last : layer_last), ///< 层末标志随对应数据入队

        .skip_req_valid(skip_req_valid),
        .skip_req_ready(skip_req_ready),
        .skip_req_addr (skip_req_addr),
        .skip_rsp_valid(skip_rsp_valid),
        .skip_rsp_ready(skip_rsp_ready),
        .skip_rsp_data (skip_rsp_data),

        .O_data_valid  (O_data_valid),
        .O_data_ready  (O_data_ready),
        .O_addr        (O_wr_addr),
        .O_data        (result_q),
        .wr_rsp_valid  (wr_rsp_valid),
        .wr_rsp_ready  (wr_rsp_ready)
    );

endmodule
