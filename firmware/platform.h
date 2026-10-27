#pragma once
// Antarmuka papan. Implementasikan di platform_<board>.cc (contoh: platform_cortexm.cc).
#include <cstddef>
#include <cstdint>

void platform_init();                                 // clock, UART, GPIO, DWT
uint32_t platform_cpu_hz();                           // frekuensi CPU aktual (SystemCoreClock)
void platform_write(const char* s);                   // tulis string ke UART
size_t platform_read(uint8_t* buf, size_t n);         // baca tepat n byte (blocking)
uint32_t platform_millis();

// Penghitung siklus (DWT->CYCCNT di Cortex-M3/M4/M7/M33).
void cycles_init();
static inline uint32_t cycles_now() {
  return *reinterpret_cast<volatile uint32_t*>(0xE0001004);  // DWT_CYCCNT
}

// Aktuator umpan balik (dipanggil dari feedback.cc).
void platform_actuate(uint8_t channel, uint8_t intensity_pct, uint16_t on_ms);
void platform_actuate_off(uint8_t channel);
