/**
 * @file Conv.v
 * @brief 使用固定 MAC 阵列执行层级时分复用卷积。
 *
 * @details 调度顺序为输出通道组、输入通道组、输出像素、卷积核位置。
 * 每个输入输出通道组对装载一次权重。中间输入组将逐像素部分和写回
 * DDR，末组加偏置并向激活和写回模块交付结果。
 *
 * @par 命名约定
 * - `cfg_` 表示层配置，`I_` 表示层配置输入握手，`O_` 表示结果输出握手及附带信息。
 * - `in_`、`out_` 表示输入、输出侧，`cin`、`cout` 表示实际通道数，
 *   `PE_IN`、`PE_OUT` 表示硬件通道并行度，`ig`、`og` 表示输入、输出通道组。
 * - `tile_` 表示权重块装载，`wt_` 表示权重，`x_` 表示输入特征，
 *   `ps_` 表示部分和，`mac_` 表示 MAC 阵列接口。
 * - `req`、`rsp` 分别表示请求和应答，`rd` 表示读取，
 *   `base`、`addr`、`offset` 分别表示基址、地址和偏移，`dst` 表示写回目标。
 * - `S_` 表示状态机状态，`tap` 表示一个卷积核位置，
 *   `kx`、`ky` 是核内坐标，`ix`、`iy` 是输入特征图坐标。
 *
 * @pre PE_IN、PE_OUT、通道数、特征尺寸、核边长和步幅均大于零。
 * @pre 层控制器按卷积尺寸公式提供输出宽高。所有有效地址可由
 *      ADDR_WIDTH 位表示，两个部分和缓冲区各能容纳一张输出特征平面。
 * @pre 权重和数据按定点有符号数解释。每路偏置与原始部分和采用 Fin+Fw 尺度，
 *      SUM_WIDTH 足以表示完整卷积累加及偏置。
 */
module Conv #(
    /**
     * @name 硬件并行度与数值位宽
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
     * @name 层尺寸与地址位宽
     * @{
     */
    parameter integer DIM_WIDTH  = 16,
    parameter integer K_WIDTH    = 3,
    parameter integer ADDR_WIDTH = 32
    /** @} */
)(
    /**
     * @name 层配置接口
     *
     * 每次输入握手锁存一层配置，最后一个结果交付时产生完成脉冲。
     * @{
     */
    input  wire                  clk, rstn,
    input  wire                  I_data_valid,
    output wire                  I_data_ready,
    input  wire [DIM_WIDTH-1:0]  cfg_cin, cfg_cout,
    input  wire [DIM_WIDTH-1:0]  cfg_in_w, cfg_in_h, cfg_out_w, cfg_out_h,
    input  wire [K_WIDTH-1:0]    cfg_kernel_size, cfg_stride, cfg_padding,
    input  wire [ADDR_WIDTH-1:0] cfg_x_base, cfg_wt_base, cfg_bias_base,
    input  wire [ADDR_WIDTH-1:0] cfg_wfrac_base,
    input  wire [4:0] cfg_in_frac,
    input  wire [ADDR_WIDTH-1:0] cfg_ps_base0, cfg_ps_base1, cfg_dst_base,
    output wire                  layer_done,
    /** @} */

    /**
     * @name DDR 权重搬运与本地 BRAM 读口
     *
     * tile_done 表示权重块已可读。若请求装载偏置，搬运器将 tile_bias
     * 保持至本组计算结束。BRAM 在 wt_rd_en 采样沿后更新读数据，并保持
     * 到下一次读使能。
     * @{
     */
    output wire                                  tile_req_valid,
    input  wire                                  tile_req_ready,
    output reg  [ADDR_WIDTH-1:0]                 tile_wt_addr, tile_bias_addr, tile_wfrac_addr,
    output wire [2*K_WIDTH-1:0]                   tile_taps,
    output wire                                  tile_load_bias,
    input  wire                                  tile_done_valid,
    output wire                                  tile_done_ready,
    input  wire [PE_OUT*BIAS_WIDTH-1:0]           tile_bias,
    input  wire [PE_OUT*8-1:0] tile_wfrac,
    output wire                                  wt_rd_en,
    output wire [2*K_WIDTH-1:0]                   wt_rd_addr,
    input  wire [PE_OUT*PE_IN*WEIGHT_WIDTH-1:0]   wt_rd_data,
    /** @} */

    /**
     * @name DDR 特征读取接口
     *
     * 每个请求返回一个像素位置的 PE_IN 路输入特征。
     * @{
     */
    output wire                           x_req_valid,
    input  wire                           x_req_ready,
    output reg  [ADDR_WIDTH-1:0]          x_req_addr,
    input  wire                           x_rsp_valid,
    output wire                           x_rsp_ready,
    input  wire [PE_IN*DATA_WIDTH-1:0]    x_rsp_data,
    /** @} */

    /**
     * @name DDR 部分和读写接口
     *
     * 读请求返回部分和。写请求返回完成应答，应答时数据须已对后续
     * DDR 读请求可见。响应使用 valid/ready 握手。
     * @{
     */
    output wire                           ps_req_valid,
    input  wire                           ps_req_ready,
    output wire                           ps_req_write,
    output wire [ADDR_WIDTH-1:0]          ps_req_addr,
    output wire [PE_OUT*SUM_WIDTH-1:0]    ps_req_data,
    input  wire                           ps_rsp_valid,
    output wire                           ps_rsp_ready,
    input  wire [PE_OUT*SUM_WIDTH-1:0]    ps_rsp_data,
    /** @} */

    /**
     * @name 结果输出接口
     *
     * 每次输出握手交付同一像素的 PE_OUT 路结果。
     * O_keep 指示有效通道，O_ch_base 为当前组的首个输出通道号。
     * @{
     */
    output wire                           O_data_valid,
    input  wire                           O_data_ready,
    output reg  [PE_OUT*SUM_WIDTH-1:0]    result_q,
    output wire [PE_OUT-1:0]             O_keep,
    output wire [PE_OUT*5-1:0] O_acc_frac, ///< 每路原始卷积结果的小数位
    output reg  [DIM_WIDTH-1:0]          O_x, O_y, O_ch_base,
    output reg  [ADDR_WIDTH-1:0]         O_dst_base
    /** @} */
);

    /**
     * @brief 向上取整的二进制对数，用于编译期位宽计算。
     * @param n 正整数并行度。
     */
    function integer ceil_log2;
        input integer n;
        integer remaining;
        begin
            ceil_log2 = 0;
            for (remaining = n - 1; remaining > 0; remaining = remaining >> 1)
                ceil_log2 = ceil_log2 + 1; ///< 统计 n-1 的有效位数
        end
    endfunction

    /**
     * @name 计算位宽与内存步长
     *
     * 打包字的最低位段对应组内第 0 路，打包字按字节取整。
     * @{
     */
    localparam integer MAC_WIDTH = DATA_WIDTH + WEIGHT_WIDTH
                                 + ceil_log2(PE_IN) + 2*K_WIDTH;
    localparam integer POS_WIDTH  = DIM_WIDTH + K_WIDTH + 2;
    localparam integer X_BYTES    = (PE_IN*DATA_WIDTH + 7) / 8;
    localparam integer WT_BYTES   = (PE_OUT*PE_IN*WEIGHT_WIDTH + 7) / 8;
    localparam integer BIAS_BYTES = (PE_OUT*BIAS_WIDTH + 7) / 8;
    localparam integer PS_BYTES   = (PE_OUT*SUM_WIDTH + 7) / 8;
    /** @} */

    /**
     * @name 层内调度与地址计算状态
     *
     * 每个核位置先分拍计算坐标、行偏移和逻辑地址，再提交读取。
     * @{
     */
    localparam [3:0] S_IDLE       = 4'd0,
                     S_TILE_REQ   = 4'd1,
                     S_TILE_WAIT  = 4'd2,
                     S_TAP_REQ    = 4'd3,
                     S_TAP_SEND   = 4'd4,
                     S_PSUM_READ  = 4'd5,
                     S_MERGE      = 4'd6,
                     S_COMMIT     = 4'd7,
                     S_WRITE_WAIT = 4'd8,
                     S_COORD      = 4'd9,
                     S_ROW        = 4'd10,
                     S_ADDR       = 4'd11;
    /** @} */

    /**
     * @brief 当前层配置及通道组、像素、卷积核位置的进度。
     *
     * ps_bank 选择上一输入组的部分和所在缓冲区。
     */
    reg [3:0] state;
    reg [DIM_WIDTH-1:0] cin, cout, in_w, in_h, out_w, out_h;
    reg [DIM_WIDTH-1:0] in_ch_base;
    reg [K_WIDTH-1:0] kernel_size, stride, padding, kx, ky;
    reg [ADDR_WIDTH-1:0] x_base, x_grp_addr, ps_base0, ps_base1, ps_offset;
    reg ps_bank;
    reg [4:0] in_frac;

    wire first_ig   = (in_ch_base == 0);
    wire last_ig    = (cin  - in_ch_base <= PE_IN);
    wire last_og    = (cout - O_ch_base <= PE_OUT);
    wire last_pixel = (O_x == out_w - 1'b1) && (O_y == out_h - 1'b1);
    wire last_tap   = (kx == kernel_size - 1'b1) &&
                      (ky == kernel_size - 1'b1);

    /**
     * @brief 当前核位置的输入坐标、行首像素偏移及 Padding 标志。
     *
     * row_offset 的单位为像素，x_req_addr 的单位为字节。
     * 数据寄存器由对应计算状态写入，无须单独复位。
     */
    reg signed [POS_WIDTH-1:0] ix, iy;
    reg [ADDR_WIDTH-1:0] row_offset;
    reg is_pad;

    /**
     * @brief 第一拍：计算卷积核当前采样点的输入坐标。
     */
    always @(posedge clk) begin
        if (state == S_COORD) begin
            ix <= O_x * stride + kx - padding;
            iy <= O_y * stride + ky - padding;
        end
    end

    /**
     * @brief 第二拍：计算行首像素偏移，并保存边界判定结果。
     *
     * Padding 点不提交 DDR 读取，但仍经过相同的调度状态。
     */
    always @(posedge clk) begin
        if (state == S_ROW) begin
            row_offset <= $unsigned(iy) * in_w; ///< 将行地址乘法隔离到独立周期
            is_pad <= (ix < 0) || (iy < 0) ||
                      (ix >= $signed({1'b0, in_w})) ||
                      (iy >= $signed({1'b0, in_h}));
        end
    end

    /**
     * @brief 第三拍：生成当前输入通道组内的逻辑字节地址。
     *
     * 输入特征按 [输入组][y][x][输入路] 排列。
     * 离开本状态后保持地址，直到当前核位置交付完成。
     */
    always @(posedge clk) begin
        if (state == S_ADDR)
            x_req_addr <= x_grp_addr +
                          (row_offset + $unsigned(ix)) * X_BYTES;
    end

    /**
     * @brief 权重块请求和地址准备完成后的核位置读取。
     *
     * 权重按 [输出组][输入组][ky][kx][输出路][输入路] 排列。
     */

    assign tile_req_valid  = (state == S_TILE_REQ);
    assign tile_done_ready = (state == S_TILE_WAIT);
    assign tile_taps       = kernel_size * kernel_size;
    assign tile_load_bias  = last_ig; ///< 末组装载本输出通道组的偏置

    assign wt_rd_addr  = ky * kernel_size + kx;
    assign x_req_valid = (state == S_TAP_REQ) && !is_pad;
    assign wt_rd_en    = (state == S_TAP_REQ) &&
                         (is_pad || x_req_ready); ///< 同步发起对应核位置的权重读取

    /**
     * @brief 阵列、DDR 部分和与下游结果之间的握手。
     *
     * 部分和读写使用同一像素偏移，读旧缓冲区、写另一块缓冲区。
     */
    wire mac_in_ready, mac_out_valid;
    wire mac_in_valid = (state == S_TAP_SEND) && (is_pad || x_rsp_valid);
    wire mac_out_ready = (state == S_MERGE) && (first_ig || ps_rsp_valid);
    wire [PE_IN*DATA_WIDTH-1:0] mac_data;
    wire [PE_OUT*MAC_WIDTH-1:0] mac_result;

    assign x_rsp_ready  = (state == S_TAP_SEND) && !is_pad && mac_in_ready;
    assign ps_req_write = (state == S_COMMIT) && !last_ig;
    assign ps_req_valid = (state == S_PSUM_READ) || ps_req_write;
    assign ps_req_addr  = ps_offset +
                          ((ps_bank ^ ps_req_write) ? ps_base1 : ps_base0);
    assign ps_req_data  = result_q;
    assign ps_rsp_ready = (state == S_WRITE_WAIT) ||
                         ((state == S_MERGE) && !first_ig && mac_out_valid); ///< 同拍接收旧部分和与阵列结果

    assign I_data_ready = rstn && (state == S_IDLE);
    assign O_data_valid = (state == S_COMMIT) && last_ig;

    wire layer_start = I_data_valid && I_data_ready;
    wire tap_fire    = mac_in_valid && mac_in_ready;
    wire pixel_done  = (O_data_valid && O_data_ready) ||
                       ((state == S_WRITE_WAIT) && ps_rsp_valid);

    assign layer_done = pixel_done && last_pixel && last_ig && last_og; ///< 最终结果握手时完成该层

    /**
     * @brief 对边界和尾组输入补零，并实例化唯一的 MAC 阵列。
     *
     * Padding 位置也向阵列送数，使每个像素的核位置数保持 K×K。
     */
    genvar in_lane;
    generate
        for (in_lane = 0; in_lane < PE_IN; in_lane = in_lane + 1) begin : GEN_X
            assign mac_data[in_lane*DATA_WIDTH +: DATA_WIDTH] =
                (is_pad || in_lane >= cin - in_ch_base)
                ? {DATA_WIDTH{1'b0}}
                : x_rsp_data[in_lane*DATA_WIDTH +: DATA_WIDTH];
        end
    endgenerate

    mac_array #(
        .INPUT_NUM    (PE_IN),
        .OUTPUT_NUM   (PE_OUT),
        .DATA_WIDTH   (DATA_WIDTH),
        .WEIGHT_WIDTH (WEIGHT_WIDTH),
        .K_WIDTH      (K_WIDTH),
        .MAC_WIDTH    (MAC_WIDTH)
    ) u_mac_array (
        .clk          (clk),
        .rstn         (rstn),
        .kernel_size  (kernel_size),
        .data_in      (mac_data),
        .weight_in    (wt_rd_data),
        .I_data_valid (mac_in_valid),
        .I_data_ready (mac_in_ready),
        .result_q     (mac_result),
        .O_data_valid (mac_out_valid),
        .O_data_ready (mac_out_ready)
    );

    /**
     * @brief 锁存整层共用的配置。
     */
    always @(posedge clk) begin
        if (layer_start) begin
            in_frac     <= cfg_in_frac;
            cin         <= cfg_cin;
            cout        <= cfg_cout;
            in_w        <= cfg_in_w;
            in_h        <= cfg_in_h;
            out_w       <= cfg_out_w;
            out_h       <= cfg_out_h;
            kernel_size <= cfg_kernel_size;
            stride      <= cfg_stride;
            padding     <= cfg_padding;
            x_base      <= cfg_x_base;
            ps_base0    <= cfg_ps_base0;
            ps_base1    <= cfg_ps_base1;
            O_dst_base  <= cfg_dst_base;
        end
    end

    /**
     * @brief 仅在阵列输入握手时推进卷积核位置。
     */
    always @(posedge clk) begin
        if (layer_start) begin
            kx <= 0;
            ky <= 0;
        end else if (tap_fire) begin
            if (kx == kernel_size - 1'b1) begin
                kx <= 0;
                ky <= last_tap ? 0 : ky + 1'b1; ///< 核末项握手后回到核左上角
            end else begin
                kx <= kx + 1'b1;
            end
        end
    end

    /**
     * @brief 在像素提交完成后推进坐标及部分和的字节偏移。
     */
    always @(posedge clk) begin
        if (layer_start || (pixel_done && last_pixel)) begin
            O_x       <= 0;
            O_y       <= 0;
            ps_offset <= 0;
        end else if (pixel_done) begin
            ps_offset <= ps_offset + PS_BYTES; ///< 每个像素占一个部分和打包字
            if (O_x == out_w - 1'b1) begin
                O_x <= 0;
                O_y <= O_y + 1'b1;
            end else begin
                O_x <= O_x + 1'b1;
            end
        end
    end

    /**
     * @brief 完成当前特征平面后推进通道组，更新内存地址和缓冲区选择。
     */
    always @(posedge clk) begin
        if (layer_start) begin
            in_ch_base     <= 0;
            O_ch_base      <= 0;
            ps_bank        <= 1'b0;
            x_grp_addr     <= cfg_x_base;
            tile_wt_addr   <= cfg_wt_base;
            tile_bias_addr <= cfg_bias_base;
            tile_wfrac_addr <= cfg_wfrac_base;
        end else if (pixel_done && last_pixel && !layer_done) begin
            tile_wt_addr <= tile_wt_addr + tile_taps * WT_BYTES; ///< 每个通道组对占一个连续权重块
            if (last_ig) begin
                in_ch_base     <= 0;
                O_ch_base      <= O_ch_base + PE_OUT;
                ps_bank        <= 1'b0;
                x_grp_addr     <= x_base;
                tile_bias_addr <= tile_bias_addr + BIAS_BYTES;
                tile_wfrac_addr <= tile_wfrac_addr + PE_OUT; ///< 每输出通道一个 Fw 字节
            end else begin
                in_ch_base <= in_ch_base + PE_IN;
                ps_bank    <= ~ps_bank; ///< 下一输入组读取本组刚写完的缓冲区
                x_grp_addr <= x_grp_addr + in_w * in_h * X_BYTES;
            end
        end
    end

    /**
     * @brief 合并当前输入组的点积和上一输入组的 DDR 部分和。
     *
     * 首组以零作为旧部分和，末组加入偏置。所有输出路共用更新条件，
     * 提交期间保持结果寄存器。
     */
    genvar out_lane;
    generate
        for (out_lane = 0; out_lane < PE_OUT; out_lane = out_lane + 1) begin : GEN_OUT_KEEP
            assign O_keep[out_lane] = (out_lane < cout - O_ch_base);
            assign O_acc_frac[out_lane*5 +: 5] = in_frac + tile_wfrac[out_lane*8 +: 8];
        end
    endgenerate

    integer lane;
    always @(posedge clk) begin
        if (mac_out_valid && mac_out_ready) begin
            for (lane = 0; lane < PE_OUT; lane = lane + 1) begin
                if (O_keep[lane])
                    result_q[lane*SUM_WIDTH +: SUM_WIDTH] <=
                        $signed(mac_result[lane*MAC_WIDTH +: MAC_WIDTH]) +
                        (first_ig ? $signed({SUM_WIDTH{1'b0}})
                                  : $signed(ps_rsp_data[lane*SUM_WIDTH +: SUM_WIDTH])) +
                        (last_ig ? $signed(tile_bias[lane*BIAS_WIDTH +: BIAS_WIDTH])
                                 : $signed({SUM_WIDTH{1'b0}})); ///< 末组对每个有效输出通道加一次偏置
                else
                    result_q[lane*SUM_WIDTH +: SUM_WIDTH] <= 0; ///< 清零末组空闲输出路
            end
        end
    end

    /**
     * @brief 调度权重装载、地址计算、核位置交付及部分和提交。
     *
     * 中间组等 DDR 写应答，末组等下游接收结果后再推进像素。
     * 等待请求或结果接收期间，不推进地址计算。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            state <= S_IDLE;
        end else if (pixel_done) begin
            if (layer_done)
                state <= S_IDLE;
            else if (last_pixel)
                state <= S_TILE_REQ;
            else
                state <= S_COORD; ///< 新像素先重新计算采样地址
        end else begin
            case (state)
                S_IDLE:       if (layer_start)    state <= S_TILE_REQ;
                S_TILE_REQ:   if (tile_req_ready) state <= S_TILE_WAIT;
                S_TILE_WAIT:  if (tile_done_valid) state <= S_COORD;
                S_COORD:      state <= S_ROW;
                S_ROW:        state <= S_ADDR;
                S_ADDR:       state <= S_TAP_REQ; ///< 地址寄存后才允许发起读取
                S_TAP_REQ:    if (wt_rd_en)       state <= S_TAP_SEND;
                S_TAP_SEND: begin
                    if (tap_fire) begin
                        if (last_tap)
                            state <= first_ig ? S_MERGE : S_PSUM_READ; ///< 当前像素的核位置已全部送入阵列
                        else
                            state <= S_COORD; ///< 下一核位置重新经过地址计算
                    end
                end
                S_PSUM_READ:  if (ps_req_ready)   state <= S_MERGE;
                S_MERGE:      if (mac_out_valid && mac_out_ready)
                                  state <= S_COMMIT;
                S_COMMIT:     if (!last_ig && ps_req_ready)
                                  state <= S_WRITE_WAIT;
                S_WRITE_WAIT: state <= S_WRITE_WAIT;
                default:      state <= S_IDLE;
            endcase
        end
    end

endmodule
