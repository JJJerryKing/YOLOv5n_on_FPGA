/**
 * @file yolo_layout.h
 * @brief 当前 640x640、INT8、PACK=8 模型的固定 DDR 布局和 GPIO 位定义。
 * @pre 参数镜像须与 PL 的 param_map.mem 来自同一次导出。
 */
#ifndef YOLO_LAYOUT_H
#define YOLO_LAYOUT_H

/**
 * @name 输入、参数和三路 Detect 存储区（单位：字节）
 * @{
 */
#define YOLO_INPUT_ADDR   0x10000000U
#define YOLO_INPUT_BYTES  3276800U
#define YOLO_PARAM_ADDR   0x12000000U
#define YOLO_PARAM_BYTES  1892816U
#define YOLO_P3_ADDR      0x10F23000U
#define YOLO_P3_BYTES     1638400U
#define YOLO_P4_ADDR      0x110B3000U
#define YOLO_P4_BYTES     409600U
#define YOLO_P5_ADDR      0x11117000U
#define YOLO_P5_BYTES     102400U
/** @} */

/**
 * @name 双通道 AXI GPIO 地址和握手位
 * @{
 */
#define YOLO_GPIO_BASE    0x41200000U
#define YOLO_CTRL_START   0x01U
#define YOLO_CTRL_ACK     0x02U
#define YOLO_ST_READY     0x01U
#define YOLO_ST_DONE      0x02U
#define YOLO_ST_ERROR     0x04U
/** @} */

/**
 * @name TCP 协议和错误码
 *
 * 12 字节消息头为 "Y5N1"、小端 u32 命令、小端 u32 负载长度。
 * 响应命令为请求命令按位或 YOLO_RESPONSE，负载首字为状态码。
 * @{
 */
#define YOLO_TCP_PORT     6001U
#define YOLO_LOAD_PARAM   1U
#define YOLO_LOAD_INPUT   2U
#define YOLO_RUN_ONCE     3U
#define YOLO_RESPONSE     0x80000000U
#define YOLO_OK           0U
#define YOLO_ERR_AXI      1U
#define YOLO_ERR_TIMEOUT  2U
#define YOLO_ERR_STATE    3U
/** @} */

/**
 * @name 推理和网络超时
 * @{
 */
#define YOLO_INFER_TIMEOUT_SEC  3600U
#define YOLO_CTRL_TIMEOUT_SEC  5U
#define YOLO_TX_TIMEOUT_SEC    120U
/** @} */
#endif
