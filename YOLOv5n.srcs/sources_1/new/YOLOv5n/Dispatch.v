/**
 * @file Dispatch.v
 * @brief 按 BUF1 至 BUF65 调度 YOLOv5n 前向网络。
 *
 * @details BUF0 在启动前已写入。命令以目标 BUF 编号索引特征、
 * 权重和偏置配置。执行端在写入对后续读取可见后脉冲 exec_done。
 */
module Dispatch (
    /**
     * @name 推理启动与完成握手
     * @{
     */
    input  wire        clk, rstn,
    input  wire        I_data_valid,
    output wire        I_data_ready,
    output wire        O_data_valid,
    input  wire        O_data_ready,
    /** @} */

    /**
     * @name 算子命令与完成信号
     * @{
     */
    output wire        cmd_valid,
    input  wire        cmd_ready,
    input  wire        exec_done,
    output reg  [6:0]  cmd_dst,
    output reg  [1:0]  cmd_op,
    output reg  [27:0] cmd_src, ///< 从低位到高位依次为四个输入 BUF 编号
    output reg  [6:0]  skip_buf,
    output reg  [2:0]  cmd_kernel, cmd_stride, cmd_pad
    /** @} */
);

    /**
     * @name 全网络调度状态
     * @{
     */
    localparam [1:0] S_IDLE = 2'd0, S_ISSUE = 2'd1,
                     S_WAIT = 2'd2, S_DONE  = 2'd3;
    /** @} */

    /**
     * @name 算子编码和缓冲区编号
     * @{
     */
    localparam [1:0] OP_CBS  = 2'd0, OP_POOL = 2'd1,
                     OP_UP2  = 2'd2, OP_HEAD = 2'd3;
    localparam [6:0] NO_BUF = 7'd127, LAST_BUF = 7'd65;
    /** @} */

    /**
     * @brief 推理与命令握手。
     */
    reg [1:0] state;
    wire start = I_data_valid && I_data_ready;

    assign I_data_ready = rstn && (state == S_IDLE);
    assign cmd_valid    = (state == S_ISSUE);
    assign O_data_valid = (state == S_DONE);

    /**
     * @brief 将目标缓冲区编号译码为算子命令。
     *
     * 默认从上一 BUF 执行 1×1 CBS。多源按 Concat 的通道顺序排列，
     * 未用的输入段和跳连均使用 NO_BUF。
     */
    always @* begin
        cmd_op     = OP_CBS;
        cmd_src    = {NO_BUF, NO_BUF, NO_BUF, (cmd_dst - 7'd1)};
        skip_buf   = NO_BUF;
        cmd_kernel = 3'd1;
        cmd_stride = 3'd1;
        cmd_pad    = 3'd0;

        case (cmd_dst)
            /**
             * @brief 首层及 Backbone、PAN 的下采样卷积。
             */
            7'd1: begin
                cmd_kernel = 3'd6;
                cmd_stride = 3'd2;
                cmd_pad    = 3'd2;
            end
            7'd2, 7'd8, 7'd16, 7'd26, 7'd51, 7'd57: begin
                cmd_kernel = 3'd3;
                cmd_stride = 3'd2;
                cmd_pad    = 3'd1;
            end

            /**
             * @brief Backbone C3 分支、残差源和拼接顺序。
             */
            7'd3,  7'd4:  cmd_src[6:0] = 7'd2;
            7'd5:         cmd_src[6:0] = 7'd3;
            7'd6:         skip_buf     = 7'd3; ///< C3_0 主分支进入 Bottleneck 前的结果
            7'd7:         cmd_src      = {NO_BUF, NO_BUF, 7'd4,  7'd6};
            7'd9,  7'd10: cmd_src[6:0] = 7'd8;
            7'd11:        cmd_src[6:0] = 7'd9;
            7'd12:        skip_buf     = 7'd9;
            7'd14:        skip_buf     = 7'd12;
            7'd15:        cmd_src      = {NO_BUF, NO_BUF, 7'd10, 7'd14};
            7'd17, 7'd18: cmd_src[6:0] = 7'd16;
            7'd19:        cmd_src[6:0] = 7'd17;
            7'd20:        skip_buf     = 7'd17;
            7'd22:        skip_buf     = 7'd20;
            7'd24:        skip_buf     = 7'd22;
            7'd25:        cmd_src      = {NO_BUF, NO_BUF, 7'd18, 7'd24};
            7'd27, 7'd28: cmd_src[6:0] = 7'd26;
            7'd29:        cmd_src[6:0] = 7'd27;
            7'd30:        skip_buf     = 7'd27;
            7'd31:        cmd_src      = {NO_BUF, NO_BUF, 7'd28, 7'd30};

            /**
             * @brief SPPF 的三次串联池化和四源拼接。
             */
            7'd33, 7'd34, 7'd35: begin
                cmd_op     = OP_POOL;
                cmd_kernel = 3'd5;
                cmd_pad    = 3'd2;
            end
            7'd36: cmd_src = {7'd35, 7'd34, 7'd33, 7'd32};

            /**
             * @brief Neck 的上采样及自顶向下跨层融合。
             */
            7'd38, 7'd45: cmd_op = OP_UP2;
            7'd39, 7'd40: cmd_src = {NO_BUF, NO_BUF, 7'd25, 7'd38};
            7'd41:        cmd_src[6:0] = 7'd39;
            7'd43:        cmd_src = {NO_BUF, NO_BUF, 7'd40, 7'd42};
            7'd46, 7'd47: cmd_src = {NO_BUF, NO_BUF, 7'd15, 7'd45};
            7'd48:        cmd_src[6:0] = 7'd46;
            7'd50:        cmd_src = {NO_BUF, NO_BUF, 7'd47, 7'd49};

            /**
             * @brief Neck 的自底向上跨层融合。
             */
            7'd52, 7'd53: cmd_src = {NO_BUF, NO_BUF, 7'd44, 7'd51};
            7'd54:        cmd_src[6:0] = 7'd52;
            7'd56:        cmd_src = {NO_BUF, NO_BUF, 7'd53, 7'd55};
            7'd58, 7'd59: cmd_src = {NO_BUF, NO_BUF, 7'd37, 7'd57};
            7'd60:        cmd_src[6:0] = 7'd58;
            7'd62:        cmd_src = {NO_BUF, NO_BUF, 7'd59, 7'd61};
            7'd42, 7'd49, 7'd55, 7'd61: begin
                cmd_kernel = 3'd3;
                cmd_pad    = 3'd1; ///< Neck Bottleneck 第二层，shortcut 关闭
            end

            /**
             * @brief Detect 头按 P3、P4、P5 写出原始预测值。
             */
            7'd63: begin
                cmd_op = OP_HEAD;
                cmd_src[6:0] = 7'd50;
            end
            7'd64: begin
                cmd_op = OP_HEAD;
                cmd_src[6:0] = 7'd56;
            end
            7'd65: begin
                cmd_op = OP_HEAD;
                cmd_src[6:0] = 7'd62;
            end
            default: ;
        endcase

        if (skip_buf != NO_BUF) begin
            cmd_kernel = 3'd3;
            cmd_pad    = 3'd1; ///< Backbone Bottleneck 第二层
        end
    end

    /**
     * @brief 写回应答后推进目标缓冲区编号。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            cmd_dst <= 7'd1;
        else if (start)
            cmd_dst <= 7'd1;
        else if ((state == S_WAIT) && exec_done && (cmd_dst != LAST_BUF))
            cmd_dst <= cmd_dst + 1'b1; ///< 等当前层写入可见后再推进
    end

    /**
     * @brief 提交命令、等待写完并交付推理完成事件。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            state <= S_IDLE;
        end else begin
            case (state)
                S_IDLE:  if (start)        state <= S_ISSUE;
                S_ISSUE: if (cmd_ready)    state <= S_WAIT;
                S_WAIT:  if (exec_done)
                             state <= (cmd_dst == LAST_BUF) ? S_DONE : S_ISSUE;
                S_DONE:  if (O_data_ready) state <= S_IDLE;
                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
