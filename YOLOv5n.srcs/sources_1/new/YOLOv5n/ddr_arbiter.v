/**
 * @file ddr_arbiter.v
 * @brief 仲裁整网 DDR 访问，并将部分和拆成五个 64 位字。
 *
 * @details 客户端编号从 0 到 4 依次为结果写回、部分和、残差读、
 * 权重读和特征读。地址和握手信号按客户端编号从低位到高位打包。
 * @pre DDR 适配器每次请求返回一个应答，包括写请求。
 * 写应答表示本次写入已对后续读取可见。
 */
module ddr_arbiter (
    /**
     * @name 客户端请求和应答
     * @{
     */
    input  wire         clk, rstn,
    input  wire [4:0]   req_valid,
    output reg  [4:0]   req_ready,
    input  wire [4:0]   req_write,
    input  wire [159:0] req_addr,
    input  wire [63:0]  result_data,
    input  wire [319:0] ps_data,
    output reg  [4:0]   rsp_valid,
    input  wire [4:0]   rsp_ready,
    output reg  [319:0] rsp_data,
    /** @} */

    /**
     * @name 单字 DDR 适配器
     * @{
     */
    output wire        mem_req_valid,
    input  wire        mem_req_ready,
    output reg         mem_req_write,
    output wire [31:0] mem_req_addr,
    output wire [63:0] mem_req_data,
    input  wire        mem_rsp_valid,
    output wire        mem_rsp_ready,
    input  wire [63:0] mem_rsp_data
    /** @} */
);

    /**
     * @name 仲裁状态和多字传输常量
     * @{
     */
    localparam [1:0] S_IDLE = 2'd0, S_REQ = 2'd1,
                     S_RESP = 2'd2, S_REPLY = 2'd3;
    localparam [2:0] CLIENT_PS = 3'd1, PS_LAST_WORD = 3'd4;
    /** @} */

    /**
     * @brief 选择请求并将应答送回该次事务的发起端。
     */
    reg [1:0] state;
    reg [2:0] owner, grant, word_idx;
    reg [31:0] base_addr;
    integer i;

    always @* begin
        grant = 3'd0;
        for (i = 4; i >= 0; i = i - 1)
            if (req_valid[i])
                grant = i[2:0]; ///< 编号较小的客户端优先

        req_ready = 5'd0;
        if ((state == S_IDLE) && (|req_valid))
            req_ready[grant] = 1'b1;

        rsp_valid = 5'd0;
        if (state == S_REPLY)
            rsp_valid[owner] = 1'b1; ///< 事务完成前保持发起端
    end

    wire accept = (state == S_IDLE) && (|req_valid);
    wire last_word = (owner != CLIENT_PS) || (word_idx == PS_LAST_WORD);

    assign mem_req_valid = (state == S_REQ);
    assign mem_req_addr  = base_addr + {26'd0, word_idx, 3'b000};
    assign mem_req_data  = rsp_data[word_idx*64 +: 64];
    assign mem_rsp_ready = (state == S_RESP);

    /**
     * @brief 锁存客户端请求的地址、读写类型及返回路由。
     */
    always @(posedge clk) begin
        if (accept) begin
            owner         <= grant;
            base_addr     <= req_addr[grant*32 +: 32];
            mem_req_write <= req_write[grant];
        end
    end

    /**
     * @brief 共用数据寄存器缓存待写数据或拼接读应答。
     */
    always @(posedge clk) begin
        if (accept && req_write[grant])
            rsp_data <= (grant == CLIENT_PS) ? ps_data : {256'd0, result_data};
        else if (mem_rsp_valid && mem_rsp_ready && !mem_req_write)
            rsp_data[word_idx*64 +: 64] <= mem_rsp_data; ///< 低地址字落入低位
    end

    /**
     * @brief 仅在当前 DDR 字收到应答后推进字序号。
     */
    always @(posedge clk) begin
        if (accept)
            word_idx <= 0;
        else if (mem_rsp_valid && mem_rsp_ready && !last_word)
            word_idx <= word_idx + 1'b1;
    end

    /**
     * @brief 串行执行一笔客户端事务并保持完成应答。
     */
    always @(posedge clk or negedge rstn) begin
        if (!rstn) begin
            state <= S_IDLE;
        end else begin
            case (state)
                S_IDLE:  if (accept)        state <= S_REQ;
                S_REQ:   if (mem_req_ready) state <= S_RESP;
                S_RESP:  if (mem_rsp_valid)
                             state <= last_word ? S_REPLY : S_REQ;
                S_REPLY: if (rsp_ready[owner])
                             state <= S_IDLE; ///< 最后一个字的应答已交付
                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
