/**
 * @file yolo_ctrl.c
 * @brief 使用当前 AXI GPIO 寄存器控制一次推理。
 */
#include "xil_io.h"
#include "xil_cache.h"
#include "xtime_l.h"
#include "xpseudo_asm.h"
#include "yolo_ctrl.h"
#include "yolo_layout.h"

/**
 * @brief 设置 GPIO 方向并清除启动和完成确认。
 */
void yolo_ctrl_init(void)
{
    Xil_Out32(YOLO_GPIO_BASE, 0U);
    Xil_Out32(YOLO_GPIO_BASE + 4U, 0U);
    Xil_Out32(YOLO_GPIO_BASE + 12U, 0xFFFFFFFFU);
    dsb();
}

/**
 * @brief 读取 ready、done 和粘滞 AXI 错误。
 */
u32 yolo_read_status(void)
{
    return Xil_In32(YOLO_GPIO_BASE + 8U);
}

/**
 * @brief 更新控制位；START 与 ACK 不得同时有效。
 */
void yolo_set_control(u32 value)
{
    dsb();
    Xil_Out32(YOLO_GPIO_BASE, value);
    dsb();
}

/**
 * @brief PL 完成写回后，使三路输出的 PS 缓存失效。
 */
void yolo_invalidate_outputs(void)
{
    Xil_DCacheInvalidateRange(YOLO_P3_ADDR, YOLO_P3_BYTES);
    Xil_DCacheInvalidateRange(YOLO_P4_ADDR, YOLO_P4_BYTES);
    Xil_DCacheInvalidateRange(YOLO_P5_ADDR, YOLO_P5_BYTES);
    dsb();
}

/**
 * @brief 将全局计时器转换为微秒，避免直接放大完整 tick 值。
 */
u64 yolo_time_us(void)
{
    XTime ticks;
    XTime_GetTime(&ticks);
    return (ticks / COUNTS_PER_SECOND) * 1000000ULL +
           (ticks % COUNTS_PER_SECOND) * 1000000ULL / COUNTS_PER_SECOND;
}
