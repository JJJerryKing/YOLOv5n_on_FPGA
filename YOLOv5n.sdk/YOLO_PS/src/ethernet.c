/**
 * @file ethernet.c
 * @brief 基于 LeNet5-on-AX7020 v1.2 的 lwIP raw TCP 接收框架改写。
 *
 * @details 保留单客户端、pbuf 链遍历、分段接收及接收完成后刷新缓存的方式。
 * 改为固定 YOLO 参数/输入装载，并通过 tcp_sent 跟踪大尺寸 logits 回传。
 */
#include <string.h>
#include "lwip/tcp.h"
#include "xil_cache.h"
#include "xpseudo_asm.h"
#include "ethernet.h"
#include "yolo_ctrl.h"
#include "yolo_layout.h"

/**
 * @name 消息头与发送调度常量
 * @{
 */
#define HEADER_BYTES 12U
#define RESULT_PREFIX_BYTES 48U
#define TX_CHUNK_BYTES 1460U
#define TX_BUDGET 4U
/** @} */

/**
 * @brief 单客户端接收、模型就绪和帧占用状态。
 *
 * run_pending 从 RUN 接收一直保持到 PL 完成确认结束。
 * 连接断开不会释放正在被 PL 使用的 DDR。
 */
static struct tcp_pcb *client;
static u8 header[HEADER_BYTES];
static u32 header_bytes, payload_bytes, payload_len, command, target;
static int params_loaded, input_loaded, run_pending;

/**
 * @brief 回传消息的前缀、排队量和确认量。
 *
 * 成功结果由前缀和三个 DDR 区段组成，不复制完整输出。
 * 每次 tcp_write 使用 COPY，最多提交 TX_BUDGET 个小块。
 */
static u8 tx_prefix[RESULT_PREFIX_BYTES];
static u32 tx_prefix_len, tx_total, tx_queued, tx_acked;
static int tx_active, tx_finished = 1;
static u64 tx_progress_us;

/**
 * @brief 读取和写入协议规定的小端 u32，避免结构体填充和未对齐访问。
 */
static u32 read_le32(const u8 *data)
{
    return (u32)data[0] | ((u32)data[1] << 8) |
           ((u32)data[2] << 16) | ((u32)data[3] << 24);
}

static void write_le32(u8 *data, u32 value)
{
    data[0] = (u8)value;
    data[1] = (u8)(value >> 8);
    data[2] = (u8)(value >> 16);
    data[3] = (u8)(value >> 24);
}

/**
 * @brief 重置当前消息解析进度，不影响已启动帧的占用状态。
 */
static void reset_rx(void)
{
    header_bytes = 0U;
    payload_bytes = 0U;
    payload_len = 0U;
    command = 0U;
    target = 0U;
}

/**
 * @brief 连接消失时清理传输状态，正在执行的帧仍由主循环收尾。
 */
static void recv_error(void *arg, err_t err)
{
    (void)arg;
    (void)err;
    client = NULL;
    tx_active = 0;
    tx_finished = 1;
    params_loaded = 0;
    input_loaded = 0;
    reset_rx();
}

/**
 * @brief 主动终止连接；调用者在接收回调中须返回 ERR_ABRT。
 */
static void abort_client(void)
{
    struct tcp_pcb *pcb = client;
    if (pcb != NULL) {
        tcp_recv(pcb, NULL);
        tcp_sent(pcb, NULL);
        tcp_err(pcb, NULL);
        client = NULL;
        tcp_abort(pcb);
    }
    recv_error(NULL, ERR_ABRT);
}

/**
 * @brief 初始化一个响应，负载首字始终为状态码。
 */
static void begin_reply(u32 cmd, u32 status, u32 body_bytes, u32 prefix_bytes)
{
    memcpy(tx_prefix, "Y5N1", 4U);
    write_le32(tx_prefix + 4U, cmd | YOLO_RESPONSE);
    write_le32(tx_prefix + 8U, body_bytes);
    write_le32(tx_prefix + 12U, status);
    tx_prefix_len = prefix_bytes;
    tx_total = HEADER_BYTES + body_bytes;
    tx_queued = 0U;
    tx_acked = 0U;
    tx_finished = (client == NULL);
    tx_active = (client != NULL);
    tx_progress_us = yolo_time_us();
}

/**
 * @brief TCP 确认全部响应后才允许复用输出区。
 */
static err_t sent_callback(void *arg, struct tcp_pcb *pcb, u16_t length)
{
    (void)arg;
    (void)pcb;
    if (tx_active) {
        tx_acked += length;
        tx_progress_us = yolo_time_us();
        if (tx_acked == tx_total) {
            tx_active = 0;
            tx_finished = 1;
        }
    }
    return ERR_OK;
}

/**
 * @brief 验证完整消息头；装载地址只由固件命令决定。
 */
static int accept_header(void)
{
    if (memcmp(header, "Y5N1", 4U) != 0)
        return 0;
    command = read_le32(header + 4U);
    payload_len = read_le32(header + 8U);
    payload_bytes = 0U;
    switch (command) {
    case YOLO_LOAD_PARAM:
        if (payload_len != YOLO_PARAM_BYTES)
            return 0;
        params_loaded = 0;
        target = YOLO_PARAM_ADDR;
        break;
    case YOLO_LOAD_INPUT:
        if (payload_len != YOLO_INPUT_BYTES)
            return 0;
        input_loaded = 0;
        target = YOLO_INPUT_ADDR;
        break;
    case YOLO_RUN_ONCE:
        if (payload_len != 0U)
            return 0;
        if (params_loaded && input_loaded) {
            run_pending = 1;
        } else {
            begin_reply(command, YOLO_ERR_STATE, 4U, 16U);
        }
        reset_rx();
        break;
    default:
        return 0;
    }
    return 1;
}

/**
 * @brief 按字节流接收消息头和负载，支持任意 TCP 分段和 pbuf 链。
 *
 * 协议采用请求/响应方式；客户端收到装载确认后才能发下一条命令。
 */
static err_t recv_callback(void *arg, struct tcp_pcb *pcb,
                           struct pbuf *p, err_t err)
{
    struct pbuf *part;
    const u8 *data;
    u32 count;
    u16_t remaining;
    (void)arg;

    if (p == NULL) {
        /* 客户端关闭连接后，主循环仍会完成已经启动的 PL 事务。 */
        abort_client();
        return ERR_ABRT;
    }
    if (err != ERR_OK || run_pending || tx_active)
        goto abort;

    for (part = p; part != NULL; part = part->next) {
        data = (const u8 *)part->payload;
        remaining = part->len;
        while (remaining != 0U) {
            if (run_pending || tx_active)
                goto abort;
            if (header_bytes < HEADER_BYTES) {
                count = HEADER_BYTES - header_bytes;
                if (count > remaining)
                    count = remaining;
                memcpy(header + header_bytes, data, count);
                header_bytes += count;
                data += count;
                remaining -= (u16_t)count;
                if (header_bytes == HEADER_BYTES && !accept_header())
                    goto abort;
            } else {
                count = payload_len - payload_bytes;
                if (count > remaining)
                    count = remaining;
                memcpy((void *)(UINTPTR)(target + payload_bytes), data, count);
                payload_bytes += count;
                data += count;
                remaining -= (u16_t)count;
                if (payload_bytes == payload_len) {
                    Xil_DCacheFlushRange(target, payload_len);
                    dsb(); ///< 先使 DDR 数据可见，再发布装载完成
                    if (command == YOLO_LOAD_PARAM)
                        params_loaded = 1;
                    else
                        input_loaded = 1;
                    begin_reply(command, YOLO_OK, 4U, 16U);
                    reset_rx();
                }
            }
        }
    }
    tcp_recved(pcb, p->tot_len);
    pbuf_free(p);
    return ERR_OK;

abort:
    pbuf_free(p);
    abort_client();
    return ERR_ABRT;
}

/**
 * @brief 仅接受一个空闲客户端，禁止新连接覆盖正在执行的帧。
 */
static err_t accept_callback(void *arg, struct tcp_pcb *pcb, err_t err)
{
    (void)arg;
    if (err != ERR_OK || client != NULL || run_pending) {
        tcp_abort(pcb);
        return ERR_ABRT;
    }
    client = pcb;
    params_loaded = 0;
    input_loaded = 0;
    tx_active = 0;
    tx_finished = 1;
    reset_rx();
    tcp_nagle_disable(pcb);
    tcp_recv(pcb, recv_callback);
    tcp_sent(pcb, sent_callback);
    tcp_err(pcb, recv_error);
    return ERR_OK;
}

/**
 * @brief 启动与参考程序相同的 6001 端口 TCP 服务。
 */
int ethernet_init(void)
{
    struct tcp_pcb *pcb = tcp_new();
    struct tcp_pcb *listener;
    if (pcb == NULL)
        return -1;
    if (tcp_bind(pcb, IP_ADDR_ANY, YOLO_TCP_PORT) != ERR_OK) {
        tcp_abort(pcb);
        return -1;
    }
    listener = tcp_listen(pcb);
    if (listener == NULL) {
        tcp_abort(pcb);
        return -1;
    }
    tcp_accept(listener, accept_callback);
    return 0;
}

/**
 * @brief 将发送偏移映射到前缀或三个输出缓冲区。
 */
static const u8 *tx_source(u32 offset, u32 *available)
{
    if (offset < tx_prefix_len) {
        *available = tx_prefix_len - offset;
        return tx_prefix + offset;
    }
    offset -= tx_prefix_len;
    if (offset < YOLO_P3_BYTES) {
        *available = YOLO_P3_BYTES - offset;
        return (const u8 *)(UINTPTR)(YOLO_P3_ADDR + offset);
    }
    offset -= YOLO_P3_BYTES;
    if (offset < YOLO_P4_BYTES) {
        *available = YOLO_P4_BYTES - offset;
        return (const u8 *)(UINTPTR)(YOLO_P4_ADDR + offset);
    }
    offset -= YOLO_P4_BYTES;
    *available = YOLO_P5_BYTES - offset;
    return (const u8 *)(UINTPTR)(YOLO_P5_ADDR + offset);
}

/**
 * @brief 在主循环中增量提交发送数据，不阻塞 GPIO 调度和 lwIP 定时器。
 */
void ethernet_poll(void)
{
    unsigned int budget;
    u32 count, available;
    const u8 *data;
    err_t err;

    if (!tx_active || client == NULL)
        return;
    if (yolo_time_us() - tx_progress_us >
        (u64)YOLO_TX_TIMEOUT_SEC * 1000000ULL) {
        abort_client();
        return;
    }
    for (budget = 0U; budget < TX_BUDGET && tx_queued < tx_total; ++budget) {
        data = tx_source(tx_queued, &available);
        count = tcp_sndbuf(client);
        if (count > TX_CHUNK_BYTES)
            count = TX_CHUNK_BYTES;
        if (count > available)
            count = available;
        if (count == 0U)
            break;
        err = tcp_write(client, data, (u16_t)count, TCP_WRITE_FLAG_COPY);
        if (err == ERR_MEM)
            break; ///< 等 TCP 确认释放发送队列后重试
        if (err != ERR_OK) {
            abort_client();
            return;
        }
        tx_queued += count;
    }
    tcp_output(client);
}

/**
 * @brief 回传结果前缀：状态、推理微秒数和三个缓冲区描述符。
 */
void ethernet_reply_result(u64 elapsed_us)
{
    begin_reply(YOLO_RUN_ONCE, YOLO_OK,
                36U + YOLO_P3_BYTES + YOLO_P4_BYTES + YOLO_P5_BYTES,
                RESULT_PREFIX_BYTES);
    write_le32(tx_prefix + 16U, (u32)elapsed_us);
    write_le32(tx_prefix + 20U, (u32)(elapsed_us >> 32));
    write_le32(tx_prefix + 24U, 63U);
    write_le32(tx_prefix + 28U, YOLO_P3_BYTES);
    write_le32(tx_prefix + 32U, 64U);
    write_le32(tx_prefix + 36U, YOLO_P4_BYTES);
    write_le32(tx_prefix + 40U, 65U);
    write_le32(tx_prefix + 44U, YOLO_P5_BYTES);
}

/**
 * @brief 出错后发送状态码，由外部复位恢复硬件。
 */
void ethernet_reply_error(u32 status)
{
    begin_reply(YOLO_RUN_ONCE, status, 4U, 16U);
}

int ethernet_connected(void) { return client != NULL; }
int ethernet_run_requested(void) { return run_pending; }
int ethernet_tx_done(void) { return tx_finished; }

/**
 * @brief PL 完成确认结束后释放本帧，下一帧必须重新加载输入。
 */
void ethernet_release_frame(void)
{
    run_pending = 0;
    input_loaded = 0;
}
