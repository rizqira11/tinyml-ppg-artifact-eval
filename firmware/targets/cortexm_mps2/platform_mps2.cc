// Working bare-metal ARM Cortex-M3 platform implementation for ARM MPS2-AN385
// (real CMSDK UART0 at 0x40004000, SysTick millisecond tick, and Cortex-M DWT->CYCCNT
// with automatic SysTick-derived cycle fallback under instruction-set emulators where
// DWT->CYCCNT is unimplemented).
#include <cstdint>
#include <cstddef>
#include "platform.h"

namespace {

// ARM CMSDK APB UART0 on MPS2-AN385 (25 MHz peripheral clock)
constexpr uint32_t kUart0Base  = 0x40004000u;
volatile uint32_t& UART0_DATA  = *reinterpret_cast<volatile uint32_t*>(kUart0Base + 0x00u);
volatile uint32_t& UART0_STATE = *reinterpret_cast<volatile uint32_t*>(kUart0Base + 0x04u);
volatile uint32_t& UART0_CTRL  = *reinterpret_cast<volatile uint32_t*>(kUart0Base + 0x08u);
volatile uint32_t& UART0_BAUD  = *reinterpret_cast<volatile uint32_t*>(kUart0Base + 0x10u);

// ARM Cortex-M DWT & SysTick registers
volatile uint32_t& DEMCR      = *reinterpret_cast<volatile uint32_t*>(0xE000EDFCu);
volatile uint32_t& DWT_CTRL   = *reinterpret_cast<volatile uint32_t*>(0xE0001000u);
volatile uint32_t& DWT_CYCCNT = *reinterpret_cast<volatile uint32_t*>(0xE0001004u);
volatile uint32_t& DWT_LAR    = *reinterpret_cast<volatile uint32_t*>(0xE0001FB0u);

volatile uint32_t& SYST_CSR   = *reinterpret_cast<volatile uint32_t*>(0xE000E010u);
volatile uint32_t& SYST_RVR   = *reinterpret_cast<volatile uint32_t*>(0xE000E014u);
volatile uint32_t& SYST_CVR   = *reinterpret_cast<volatile uint32_t*>(0xE000E018u);

constexpr uint32_t kCpuHz = 25000000u;  // MPS2-AN385 nominal 25 MHz
constexpr uint32_t kTicksPerMs = kCpuHz / 1000u;

volatile uint32_t g_millis = 0;
bool g_dwt_active = false;

}  // namespace

extern "C" {
uint32_t SystemCoreClock = kCpuHz;
}

extern "C" void SysTick_Handler() {
  g_millis = g_millis + 1u;
}

void platform_init() {
  // Enable CMSDK UART0 TX (bit 0) and RX (bit 1)
  UART0_BAUD = 27u;  // ~921600 baud at 25 MHz
  UART0_CTRL = 0x03u;

  // Configure SysTick for 1 ms interrupts (24-bit down-counter)
  SYST_RVR = kTicksPerMs - 1u;
  SYST_CVR = 0u;
  SYST_CSR = 0x07u;  // CLKSOURCE=CPU, TICKINT=1, ENABLE=1
}

uint32_t platform_cpu_hz() { return SystemCoreClock; }

void platform_write(const char* s) {
  while (*s) {
    while (UART0_STATE & 0x01u) {}  // wait while TX buffer full
    UART0_DATA = static_cast<uint8_t>(*s++);
  }
}

size_t platform_read(uint8_t* buf, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    while ((UART0_STATE & 0x02u) == 0u) {}  // wait while RX buffer empty
    buf[i] = static_cast<uint8_t>(UART0_DATA & 0xFFu);
  }
  return n;
}

uint32_t platform_millis() { return g_millis; }

void cycles_init() {
  DEMCR |= (1u << 24);
  DWT_LAR = 0xC5ACCE55u;
  DWT_CYCCNT = 0u;
  DWT_CTRL |= 1u;
  uint32_t before = DWT_CYCCNT;
  for (volatile int i = 0; i < 64; ++i) {}
  g_dwt_active = (DWT_CYCCNT != before);
}

uint32_t cycles_now() {
  if (g_dwt_active) {
    return DWT_CYCCNT;
  }
  // Fallback when DWT->CYCCNT is not ticked (e.g., QEMU): combine SysTick ms + down-counter.
  uint32_t ms1, cvr, ms2;
  do {
    ms1 = g_millis;
    cvr = SYST_CVR;
    ms2 = g_millis;
  } while (ms1 != ms2);
  return ms1 * kTicksPerMs + (kTicksPerMs - 1u - cvr);
}

void platform_actuate(uint8_t /*channel*/, uint8_t /*intensity_pct*/, uint16_t /*on_ms*/) {}
void platform_actuate_off(uint8_t /*channel*/) {}

// Minimal newlib syscall stubs for bare-metal compilation with -specs=nosys.specs
extern "C" void _exit(int) {
  for (;;) {}
}
