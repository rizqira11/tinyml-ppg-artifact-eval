#pragma once
// Board abstraction interface. Implement in a target-specific file
// (e.g., firmware/targets/cortexm_mps2/platform_mps2.cc or firmware/targets/esp32/src/platform_esp32.cc).
#include <cstddef>
#include <cstdint>

void platform_init();                                 // clock, UART, GPIO, cycle counter
uint32_t platform_cpu_hz();                           // actual CPU frequency (Hz)
void platform_write(const char* s);                   // write NUL-terminated string to UART
size_t platform_read(uint8_t* buf, size_t n);         // read exactly n bytes (blocking)
uint32_t platform_millis();

// Hardware cycle counter (Cortex-M DWT->CYCCNT or ESP32 esp_cpu_get_cycle_count()).
void cycles_init();
uint32_t cycles_now();

// Closed-loop feedback actuator hooks (non-blocking trigger).
void platform_actuate(uint8_t channel, uint8_t intensity_pct, uint16_t on_ms);
void platform_actuate_off(uint8_t channel);
