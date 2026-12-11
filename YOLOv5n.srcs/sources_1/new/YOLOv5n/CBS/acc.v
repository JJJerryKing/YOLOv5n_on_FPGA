/**
 * @file acc.v
 * @brief 输入通道并行乘加流水模块
 *
 * 每个输入事务包含INPUT_NUM组数据和权重。第一级完成并行乘法，
 * 后续流水级每周期完成一级二叉加法树。各级均支持valid/ready反压。
 */
module acc #(
    /**
     * @name 数据通路参数
     * @{
     */
    parameter integer DATA_WIDTH   = 8,
    parameter integer WEIGHT_WIDTH = 8,
    parameter integer INPUT_NUM    = 8,
    parameter integer ACC_WIDTH    =
        DATA_WIDTH + WEIGHT_WIDTH + ceil_log2(INPUT_NUM)
    /** @} */
)(
    /**
     * @name 时钟与复位接口
     * @{
     */
    input  wire                                      clk,
    input  wire                                      rstn,
    /** @} */

    /**
     * @name 输入数据接口
     * @{
     */
    input  wire [DATA_WIDTH*INPUT_NUM-1:0]           data_in,
    input  wire [WEIGHT_WIDTH*INPUT_NUM-1:0]         weight_in,
    input  wire                                      I_data_valid,
    output wire                                      I_data_ready,
    /** @} */

    /**
     * @name 输出数据接口
     * @{
     */
    output wire signed [ACC_WIDTH-1:0]               result_q,
    output wire                                      O_data_valid,
    input  wire                                      O_data_ready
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
 * @name 加法树参数
 *
 * TREE_SIZE为不小于INPUT_NUM的最小2次幂，空闲叶节点补零。
 * @{
 */
localparam integer MUL_WIDTH   = DATA_WIDTH + WEIGHT_WIDTH;
localparam integer TREE_LEVELS = ceil_log2(INPUT_NUM);
localparam integer TREE_SIZE   = 1 << TREE_LEVELS;
/** @} */

/**
 * @brief 并行有符号乘法
 *
 * 输入总线按低位到高位依次对应第0至INPUT_NUM-1个并行通道。
 */
wire [MUL_WIDTH*INPUT_NUM-1:0] mul_result;

genvar lane_idx;
generate
    for (lane_idx = 0; lane_idx < INPUT_NUM; lane_idx = lane_idx + 1) begin : GEN_MUL
        wire signed [DATA_WIDTH-1:0]   data_lane;
        wire signed [WEIGHT_WIDTH-1:0] weight_lane;
        wire signed [MUL_WIDTH-1:0]    product;

        assign data_lane =
            data_in[lane_idx*DATA_WIDTH +: DATA_WIDTH];
        assign weight_lane =
            weight_in[lane_idx*WEIGHT_WIDTH +: WEIGHT_WIDTH];
        assign product = data_lane * weight_lane; ///< 每通道一个有符号乘法器
        assign mul_result[lane_idx*MUL_WIDTH +: MUL_WIDTH] = product;
    end
endgenerate

/**
 * @brief 加法树流水寄存器
 *
 * 第0级保存乘法结果，其余级保存对应层的加法结果。
 * stage_valid和stage_ready共同控制各级数据前进或保持。
 */
reg signed [ACC_WIDTH-1:0]
    stage_data [0:(TREE_LEVELS+1)*TREE_SIZE-1];
reg  [TREE_LEVELS:0] stage_valid;
wire [TREE_LEVELS:0] stage_ready;

/**
 * @brief 流水线反压链
 *
 * 当前级为空或者下一级能够接收数据时，当前级允许前进。
 */
assign stage_ready[TREE_LEVELS] =
    ~stage_valid[TREE_LEVELS] | O_data_ready;

genvar ready_idx;
generate
    for (ready_idx = 0; ready_idx < TREE_LEVELS; ready_idx = ready_idx + 1) begin : GEN_READY
        assign stage_ready[ready_idx] =
            ~stage_valid[ready_idx] | stage_ready[ready_idx+1];
    end
endgenerate

assign I_data_ready = stage_ready[0];             ///< 输入级能够接收新事务
assign O_data_valid = stage_valid[TREE_LEVELS];   ///< 根节点结果有效
assign result_q = stage_data[TREE_LEVELS*TREE_SIZE]; ///< 输出加法树根节点

/**
 * @brief 更新各流水级有效标志
 *
 * 只有对应流水级允许前进时才更新valid；阻塞时保持原状态。
 */
integer valid_idx;
always @(posedge clk or negedge rstn) begin
    if (!rstn) begin
        stage_valid <= {(TREE_LEVELS+1){1'b0}};
    end else begin
        if (stage_ready[0])
            stage_valid[0] <= I_data_valid;

        for (valid_idx = 1; valid_idx <= TREE_LEVELS; valid_idx = valid_idx + 1) begin
            if (stage_ready[valid_idx])
                stage_valid[valid_idx] <= stage_valid[valid_idx-1];
        end
    end
end

/**
 * @brief 锁存并行乘法结果
 *
 * 输入事务被接收时，将INPUT_NUM个乘积符号扩展到累加位宽，
 * 并将补齐到TREE_SIZE的其余叶节点写零。
 */
integer input_idx;
always @(posedge clk) begin
    if (stage_ready[0] && I_data_valid) begin
        for (input_idx = 0; input_idx < INPUT_NUM; input_idx = input_idx + 1) begin
            stage_data[input_idx] <=
                {{(ACC_WIDTH-MUL_WIDTH){
                    mul_result[(input_idx+1)*MUL_WIDTH-1]}},
                  mul_result[input_idx*MUL_WIDTH +: MUL_WIDTH]}; ///< 乘积符号扩展
        end

        for (input_idx = INPUT_NUM; input_idx < TREE_SIZE; input_idx = input_idx + 1)
            stage_data[input_idx] <= {ACC_WIDTH{1'b0}}; ///< 空闲叶节点补零
    end
end

/**
 * @brief 执行流水二叉加法树
 *
 * 每个时钟周期最多推进一级加法。下一级阻塞时，当前级结果保持不变。
 */
integer level_idx;
integer node_idx;
always @(posedge clk) begin
    for (level_idx = 0; level_idx < TREE_LEVELS; level_idx = level_idx + 1) begin
        if (stage_ready[level_idx+1] && stage_valid[level_idx]) begin
            for (node_idx = 0;
                 node_idx < (TREE_SIZE >> (level_idx+1));
                 node_idx = node_idx + 1) begin
                stage_data[(level_idx+1)*TREE_SIZE+node_idx] <=
                    $signed(stage_data[level_idx*TREE_SIZE+node_idx*2]) +
                    $signed(stage_data[level_idx*TREE_SIZE+node_idx*2+1]); ///< 相邻节点求和
            end
        end
    end
end

endmodule
