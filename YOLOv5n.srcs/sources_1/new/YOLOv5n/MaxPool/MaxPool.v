/**
 * @file MaxPool.v
 * @brief 通道并行、窗口内逐点比较的有符号最大池化。
 *
 * @details 每次输入握手接收同一空间位置的全部并行通道。
 * 窗口首点初始化最大值，窗口末点参与比较并产生有效输出。
 * @pre 单点窗口同时置位 I_window_first 和 I_window_last。
 * @pre 外部控制器在输入反压时保持数据和窗口标志。
 */
module MaxPool #(
    /**
     * @name 通道并行度与单通道位宽
     * @{
     */
    parameter integer LANES      = 8,
    parameter integer DATA_WIDTH = 8
    /** @} */
)(
    /**
     * @name 时钟与低有效复位
     * @{
     */
    input  wire                        clk,
    input  wire                        rstn,
    /** @} */

    /**
     * @name 窗口输入和握手
     *
     * 最低位段对应第 0 路，各路按有符号补码解释。
     * @{
     */
    input  wire [LANES*DATA_WIDTH-1:0] data_in,
    input  wire                        I_window_first,
    input  wire                        I_window_last,
    input  wire                        I_data_valid,
    output wire                        I_data_ready,
    /** @} */

    /**
     * @name 最大值输出和握手
     * @{
     */
    output reg  [LANES*DATA_WIDTH-1:0] result_q,
    output reg                         O_data_valid,
    input  wire                        O_data_ready
    /** @} */
);

    /**
     * @brief 输出槽为空或结果将在本拍交付时接收新输入。
     */
    assign I_data_ready = rstn && (!O_data_valid || O_data_ready);

    /**
     * @brief 在输入握手时按通道更新窗口最大值。
     *
     * 首点覆盖前一窗口的结果，后续点逐路做有符号比较。
     * result_q 在窗口结束后直接作为待交付结果。
     */
    integer lane;
    always @(posedge clk) begin
        if (I_data_valid && I_data_ready) begin
            for (lane = 0; lane < LANES; lane = lane + 1) begin
                if (I_window_first ||
                    ($signed(data_in[lane*DATA_WIDTH +: DATA_WIDTH]) >
                     $signed(result_q[lane*DATA_WIDTH +: DATA_WIDTH])))
                    result_q[lane*DATA_WIDTH +: DATA_WIDTH] <=
                        data_in[lane*DATA_WIDTH +: DATA_WIDTH]; ///< 首点或更大值写入
            end
        end
    end

    /**
     * @brief 窗口末点产生有效输出，反压期间保持有效位。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn)
            O_data_valid <= 1'b0;
        else if (I_data_ready)
            O_data_valid <= I_data_valid && I_window_last; ///< 与末点比较结果同拍
    end

endmodule
