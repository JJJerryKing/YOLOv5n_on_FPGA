/**
 * @file weight_tile.v
 * @brief 从 DDR 装载一个 PACK=8 权重块和可选偏置。
 *
 * @details 每个核位置依次发送八个 64 位字，每个字包含同一输出路的
 * 八个 INT8 权重。偏置块由四个 64 位字组成，每个字含两路 INT32 偏置。
 * @pre tile_taps 为 1 到 63，DDR 低地址对应打包字的低位。
 * @pre CBS 在装载完成握手之后读取权重，装载期间暂停 BRAM 读取。
 */
module weight_tile (
    /**
     * @name CBS 权重块请求及 BRAM 读取
     * @{
     */
    input  wire         clk, rstn,
    input  wire         tile_req_valid,
    output wire         tile_req_ready,
    input  wire [31:0]  tile_wt_addr, tile_bias_addr, tile_wfrac_addr,
    input  wire [5:0]   tile_taps,
    input  wire         tile_load_bias,
    output wire         tile_done_valid,
    input  wire         tile_done_ready,
    output reg  [255:0] tile_bias,
    output reg  [63:0] tile_wfrac, ///< 八路权重小数位
    input  wire         wt_rd_en,
    input  wire [5:0]   wt_rd_addr,
    output wire [511:0] wt_rd_data,
    /** @} */

    /**
     * @name DDR 仲裁器客户端
     * @{
     */
    output wire        rd_req_valid,
    input  wire        rd_req_ready,
    output reg  [31:0] rd_req_addr,
    input  wire        rd_rsp_valid,
    output wire        rd_rsp_ready,
    input  wire [63:0] rd_rsp_data
    /** @} */
);

    /**
     * @name 装载状态及每项最后一个字
     * @{
     */
    localparam [1:0] S_IDLE = 2'd0, S_REQ = 2'd1,
                     S_RESP = 2'd2, S_DONE = 2'd3;
    localparam [2:0] WT_LAST_WORD = 3'd7, BIAS_LAST_WORD = 3'd3;
    /** @} */

    /**
     * @brief 管理权重块请求并锁存可选偏置的配置。
     */
    reg [1:0] state;
    reg [5:0] taps, tap_idx;
    reg [2:0] word_idx;
    reg [31:0] bias_addr, wfrac_addr;
    reg load_bias;
    /** @brief 三种装载阶段；Fw 随最后输入组的偏置一起装载。 */
    localparam [1:0] PH_WT = 0, PH_BIAS = 1, PH_FRAC = 2;
    reg [1:0] phase;

    assign tile_req_ready  = rstn && (state == S_IDLE);
    assign tile_done_valid = (state == S_DONE);
    assign rd_req_valid = (state == S_REQ);
    assign rd_rsp_ready = (state == S_RESP);

    wire start = tile_req_valid && tile_req_ready;
    wire rd_fire = rd_rsp_valid && rd_rsp_ready;
    wire last_wt = (tap_idx == taps - 1'b1) && (word_idx == WT_LAST_WORD);
    wire last_word = (phase == PH_FRAC) ||
                     ((phase == PH_WT) && last_wt && !load_bias);

    always @(posedge clk) begin
        if (start) begin
            taps      <= tile_taps;
            bias_addr <= tile_bias_addr;
            wfrac_addr <= tile_wfrac_addr;
            load_bias <= tile_load_bias;
        end
    end

    /**
     * @brief 逐字装载，完成权重后按需切换到偏置块。
     */
    always @(posedge clk) begin
        if (start) begin
            tap_idx    <= 0;
            word_idx   <= 0;
            phase <= PH_WT;
            rd_req_addr <= tile_wt_addr;
        end else if (rd_fire && !last_word) begin
            if ((phase == PH_WT) && last_wt) begin
                phase       <= PH_BIAS;
                word_idx    <= 0;
                rd_req_addr <= bias_addr; ///< 权重块已完整，装载本输出组的偏置
            end else if ((phase == PH_BIAS) && (word_idx == BIAS_LAST_WORD)) begin
                phase <= PH_FRAC;
                word_idx <= 0;
                rd_req_addr <= wfrac_addr; ///< 最后一笔元数据读取完成后才交付权重块
            end else begin
                word_idx    <= word_idx + 1'b1;
                rd_req_addr <= rd_req_addr + 32'd8;
                if ((phase == PH_WT) && (word_idx == WT_LAST_WORD))
                    tap_idx <= tap_idx + 1'b1;
            end
        end
    end

    /**
     * @brief 按输出路组织同步读权重缓存。
     */
    genvar lane;
    generate
        for (lane = 0; lane < 8; lane = lane + 1) begin : GEN_WT
            reg [63:0] mem [0:63];
            reg [63:0] q;
            always @(posedge clk) begin
                if (rd_fire && (phase == PH_WT) && (word_idx == lane))
                    mem[tap_idx] <= rd_rsp_data;
                else if (wt_rd_en)
                    q <= mem[wt_rd_addr]; ///< 使能采样沿后给出权重并保持
            end
            assign wt_rd_data[lane*64 +: 64] = q;
        end
    endgenerate

    /**
     * @brief 保持装载后的偏置，供当前输出通道组复用。
     */
    always @(posedge clk) begin
        if (rd_fire && (phase == PH_BIAS))
            tile_bias[word_idx[1:0]*64 +: 64] <= rd_rsp_data;
    end

    /** @brief 保持当前输出组的 Fw，直到下一次装载。 */
    always @(posedge clk) begin
        if (rd_fire && (phase == PH_FRAC))
            tile_wfrac <= rd_rsp_data;
    end

    /**
     * @brief 装载请求和读应答串行执行。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            state <= S_IDLE;
        end else begin
            case (state)
                S_IDLE: if (start)          state <= S_REQ;
                S_REQ:  if (rd_req_ready)   state <= S_RESP;
                S_RESP: if (rd_fire)        state <= last_word ? S_DONE : S_REQ;
                S_DONE: if (tile_done_ready)
                            state <= S_IDLE; ///< 交付完成后允许下一权重块
                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
