/**
 * @file mac_array.v
 * @brief 固定通道并行度的卷积 MAC 阵列。
 *
 * @details 每次输入握手传入一个卷积核位置的特征和权重。
 * 每次输出握手返回同一输出像素、同一输入通道组的多路部分和。
 * @pre INPUT_NUM 和 OUTPUT_NUM 均大于零。kernel_size 大于零，
 * 并保持到当前层的最后一组结果完成输出握手。
 */
module mac_array #(
    /**
     * @name 通道并行度与操作数位宽
     * @{
     */
    parameter integer INPUT_NUM    = 8,
    parameter integer OUTPUT_NUM   = 8,
    parameter integer DATA_WIDTH   = 8,
    parameter integer WEIGHT_WIDTH = 8,
    /** @} */

    /**
     * @name 卷积核配置与部分和位宽
     * @{
     */
    parameter integer K_WIDTH   = 3,
    parameter integer MAC_WIDTH = DATA_WIDTH + WEIGHT_WIDTH
                                + ceil_log2(INPUT_NUM) + 2*K_WIDTH
    /** @} */
)(
    /**
     * @name 时钟、复位与层配置
     * @{
     */
    input  wire                                         clk,
    input  wire                                         rstn,
    input  wire [K_WIDTH-1:0]                            kernel_size, ///< 运行时配置的方形卷积核边长
    /** @} */

    /**
     * @name 输入数据与握手
     * @details 权重按输出通道分段，每段包含 INPUT_NUM 个权重。
     * 低位段对应输出通道 0，段内最低位的权重对应输入通道 0。
     * @{
     */
    input  wire [INPUT_NUM*DATA_WIDTH-1:0]               data_in,
    input  wire [OUTPUT_NUM*INPUT_NUM*WEIGHT_WIDTH-1:0]  weight_in,
    input  wire                                         I_data_valid,
    output wire                                         I_data_ready,
    /** @} */

    /**
     * @name 输出数据与握手
     * @details 各段为独立的有符号部分和，低位段对应输出通道 0。
     * @{
     */
    output wire [OUTPUT_NUM*MAC_WIDTH-1:0]               result_q,
    output wire                                         O_data_valid,
    input  wire                                         O_data_ready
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
     * @brief 汇总各输出通道的握手信号。
     *
     * 各 MAC 共用复位、核大小和握手输入，内部控制与操作数值无关，
     * 因此各通道的输入与输出握手同步推进。
     */
    wire [OUTPUT_NUM-1:0] mac_in_ready;
    wire [OUTPUT_NUM-1:0] mac_out_valid;

    assign I_data_ready = &mac_in_ready;  ///< 所有通道均可接收输入
    assign O_data_valid = &mac_out_valid; ///< 所有通道的部分和均有效

    /**
     * @brief 为每个并行输出通道实例化一个 MAC。
     *
     * 输入特征广播至所有实例，各实例使用对应的权重分段。
     * MAC 内部对核位置循环累加，阵列规模由通道并行度决定。
     */
    genvar out_idx;
    generate
        for (out_idx = 0; out_idx < OUTPUT_NUM; out_idx = out_idx + 1) begin : GEN_MAC
            mac #(
                .INPUT_NUM    (INPUT_NUM),
                .DATA_WIDTH   (DATA_WIDTH),
                .WEIGHT_WIDTH (WEIGHT_WIDTH),
                .K_WIDTH      (K_WIDTH),
                .MAC_WIDTH    (MAC_WIDTH)
            ) u_mac (
                .clk          (clk),
                .rstn         (rstn),
                .kernel_size  (kernel_size),
                .data_in      (data_in), ///< 广播同一组输入特征
                .weight_in    (weight_in[out_idx*INPUT_NUM*WEIGHT_WIDTH
                                        +: INPUT_NUM*WEIGHT_WIDTH]), ///< 选取本输出通道的权重
                .I_data_valid (I_data_valid),
                .I_data_ready (mac_in_ready[out_idx]),
                .result_q     (result_q[out_idx*MAC_WIDTH +: MAC_WIDTH]), ///< 打包本输出通道的部分和
                .O_data_valid (mac_out_valid[out_idx]),
                .O_data_ready (O_data_ready)
            );
        end
    endgenerate

endmodule
