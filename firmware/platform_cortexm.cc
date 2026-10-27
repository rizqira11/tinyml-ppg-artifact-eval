// Contoh implementasi platform untuk Cortex-M. Ganti bagian UART/GPIO/PWM dengan HAL papan Anda.
#include "platform.h"

#define DEMCR      (*reinterpret_cast<volatile uint32_t*>(0xE000EDFC))
#define DWT_CTRL   (*reinterpret_cast<volatile uint32_t*>(0xE0001000))
#define DWT_CYCCNT (*reinterpret_cast<volatile uint32_t*>(0xE0001004))
#define DWT_LAR    (*reinterpret_cast<volatile uint32_t*>(0xE0001FB0))

extern "C" uint32_t SystemCoreClock;  // dari CMSIS system_<device>.c

void cycles_init() {
  DEMCR |= (1u << 24);   // TRCENA
  DWT_LAR = 0xC5ACCE55;  // buka kunci (perlu di Cortex-M7, diabaikan di M4)
  DWT_CYCCNT = 0;
  DWT_CTRL |= 1u;        // CYCCNTENA
}

uint32_t platform_cpu_hz() { return SystemCoreClock; }

// ---- TODO: sambungkan ke HAL papan ------------------------------------------
// Contoh STM32 HAL:
//   extern UART_HandleTypeDef huart2;
//   void platform_write(const char* s) { HAL_UART_Transmit(&huart2, (uint8_t*)s, strlen(s), HAL_MAX_DELAY); }
//   size_t platform_read(uint8_t* b, size_t n) { HAL_UART_Receive(&huart2, b, n, HAL_MAX_DELAY); return n; }
//   uint32_t platform_millis() { return HAL_GetTick(); }
__attribute__((weak)) void platform_init() { cycles_init(); }
__attribute__((weak)) void platform_write(const char*) {}
__attribute__((weak)) size_t platform_read(uint8_t*, size_t n) { return n; }
__attribute__((weak)) uint32_t platform_millis() { return 0; }
__attribute__((weak)) void platform_actuate(uint8_t, uint8_t, uint16_t) {}
__attribute__((weak)) void platform_actuate_off(uint8_t) {}
