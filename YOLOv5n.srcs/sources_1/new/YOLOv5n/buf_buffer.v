/**
 * @file buf_buffer.v
 * @brief 特征读取地址重映射、请求缓存和双项 DDR 响应 FIFO。
 *
 * @details 算子以拼接后逻辑张量的字节偏移发起请求。每笔 DDR 读取
 * 返回一个打包字，响应进入 FIFO 后按请求顺序交付。
 * 输入握手时寄存映射地址，随后独立向 DDR 提交请求。
 * @pre 输入段按逻辑地址从低到高配置，未用的尾段大小为零。
 * @pre 地址偏移落在有效段内，段配置保持到本算子所有读响应交付。
 * @pre DDR 响应支持反压，复位同时清空本模块和 DDR 适配器的读事务。
 */
module buf_buffer #(
    /**
     * @name DDR 地址和打包字位宽
     * @{
     */
    parameter integer ADDR_WIDTH = 32,
    parameter integer DATA_WIDTH = 64
    /** @} */
)(
    /**
     * @name 时钟、输入段配置及逻辑读请求
     * @{
     */
    input  wire                  clk, rstn,
    input  wire [ADDR_WIDTH-1:0] cfg_base0, cfg_base1, cfg_base2, cfg_base3,
    input  wire [ADDR_WIDTH-1:0] cfg_bytes0, cfg_bytes1, cfg_bytes2,
    input  wire                  I_data_valid,
    output wire                  I_data_ready,
    input  wire [ADDR_WIDTH-1:0] I_addr,
    /** @} */

    /**
     * @name DDR 读请求和响应
     * @{
     */
    output wire                  ddr_req_valid,
    input  wire                  ddr_req_ready,
    output reg  [ADDR_WIDTH-1:0] ddr_req_addr,
    input  wire                  ddr_rsp_valid,
    output wire                  ddr_rsp_ready,
    input  wire [DATA_WIDTH-1:0] ddr_rsp_data,
    /** @} */

    /**
     * @name 读结果及反压
     * @{
     */
    output wire                  O_data_valid,
    input  wire                  O_data_ready,
    output wire [DATA_WIDTH-1:0] O_data
    /** @} */
);

    /**
     * @name 特征读事务状态
     *
     * 每次只接收一笔请求，依次经过地址缓存、请求提交和响应接收。
     * @{
     */
    localparam [1:0] RD_IDLE = 2'd0,
                     RD_REQ  = 2'd1,
                     RD_RESP = 2'd2;
    /** @} */

    /**
     * @brief 接收逻辑读请求，完成分段映射并寄存物理地址。
     *
     * DDR 尚未接收请求时，地址寄存器保持不变。
     */
    wire [ADDR_WIDTH-1:0] seg2_start = cfg_bytes0 + cfg_bytes1;
    wire [ADDR_WIDTH-1:0] seg3_start = seg2_start + cfg_bytes2;

    always @(posedge clk) begin
        if (I_data_valid && I_data_ready) begin
            if (I_addr < cfg_bytes0)
                ddr_req_addr <= cfg_base0 + I_addr;
            else if (I_addr < seg2_start)
                ddr_req_addr <= cfg_base1 + (I_addr - cfg_bytes0);
            else if (I_addr < seg3_start)
                ddr_req_addr <= cfg_base2 + (I_addr - seg2_start);
            else
                ddr_req_addr <= cfg_base3 + (I_addr - seg3_start); ///< 保留段内字节偏移
        end
    end

    /**
     * @brief 接收请求前预留 FIFO 空间，并独立执行 DDR 握手。
     *
     * 输入 ready 不再直接依赖 DDR ready。
     */
    reg [1:0] rd_state;
    reg wr_ptr, rd_ptr;
    reg [1:0] count;
    reg [DATA_WIDTH-1:0] fifo [0:1];

    wire push = ddr_rsp_valid && ddr_rsp_ready;
    wire pop  = O_data_valid && O_data_ready;

    assign ddr_req_valid = (rd_state == RD_REQ); ///< 请求未接收时持续有效
    assign I_data_ready  = rstn && (rd_state == RD_IDLE) && (count < 2'd2);
    assign ddr_rsp_ready = (rd_state == RD_RESP) && (count < 2'd2);
    assign O_data_valid  = (count != 2'd0);
    assign O_data        = fifo[rd_ptr]; ///< 输出反压时保持队首

    /**
     * @brief 跟踪地址缓存、请求提交和响应入队。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            rd_state <= RD_IDLE;
        end else begin
            case (rd_state)
                RD_IDLE:
                    if (I_data_valid && I_data_ready)
                        rd_state <= RD_REQ; ///< 同拍寄存物理地址
                RD_REQ:
                    if (ddr_req_valid && ddr_req_ready)
                        rd_state <= RD_RESP;
                RD_RESP:
                    if (push)
                        rd_state <= RD_IDLE; ///< 响应入队后允许下一笔请求
                default:
                    rd_state <= RD_IDLE;
            endcase
        end
    end

    /**
     * @brief 随读写握手更新 FIFO 指针和占用量。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            wr_ptr <= 1'b0;
            rd_ptr <= 1'b0;
            count  <= 2'd0;
        end else begin
            if (push)
                wr_ptr <= ~wr_ptr;
            if (pop)
                rd_ptr <= ~rd_ptr;

            case ({push, pop})
                2'b10: count <= count + 1'b1;
                2'b01: count <= count - 1'b1;
                default: ;
            endcase
        end
    end

    /**
     * @brief 保存已接收的 DDR 响应。
     */
    always @(posedge clk) begin
        if (push)
            fifo[wr_ptr] <= ddr_rsp_data; ///< 响应握手才写入 FIFO
    end

endmodule
