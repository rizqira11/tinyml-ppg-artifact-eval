// Generic ARM Cortex-M3/M4/M7/M33 cycle-counter adapter.
// For a complete, working bare-metal Cortex-M build (UART + SysTick + DWT + linker script),
// see firmware/targets/cortexm_mps2/. For physical ESP32-C3 / ESP32-WROOM-32 targets,
// see firmware/targets/esp32/.
#include "platform.h"

#define DEMCR      (*reinterpret_cast<volatile uint32_t*>(0xE000EDFC))
#define DWT_CTRL   (*reinterpret_cast<volatile uint32_t*>(0xE0001000))
#define DWT_CYCCNT (*reinterpret_cast<volatile uint32_t*>(0xE0001004))
#define DWT_LAR    (*reinterpret_cast<volatile uint32_t*>(0xE0001FB0))

extern "C" uint32_t SystemCoreClock;

void cycles_init() {
  DEMCR |= (1u << 24);   // TRCENA
  DWT_LAR = 0xC5ACCE55;  // unlock (required on Cortex-M7, ignored on M3/M4)
  DWT_CYCCNT = 0;
  DWT_CTRL |= 1u;        // CYCCNTENA
}

uint32_t cycles_now() { return DWT_CYCCNT; }

uint32_t platform_cpu_hz() { return SystemCoreClock; }
