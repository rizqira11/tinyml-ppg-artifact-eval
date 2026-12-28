// Working physical-hardware platform implementation for ESP32-C3 (RISC-V) and ESP32-WROOM-32 (Xtensa).
// Uses esp_cpu_get_cycle_count() for cycle-accurate per-stage timing, Serial UART for binary replay,
// and LEDC PWM for non-blocking actuator triggers.
#include <Arduino.h>
#include <esp_cpu.h>
#include "platform.h"

extern "C" int tinyml_eval_main();

static constexpr int kPinLed = 2;
static constexpr int kPinVib = 4;

void platform_init() {
  Serial.begin(921600);
  while (!Serial) {
    delay(10);
  }
  pinMode(kPinLed, OUTPUT);
  pinMode(kPinVib, OUTPUT);
  digitalWrite(kPinLed, LOW);
  digitalWrite(kPinVib, LOW);
}

uint32_t platform_cpu_hz() {
  return static_cast<uint32_t>(getCpuFrequencyMhz()) * 1000000u;
}

void platform_write(const char* s) {
  Serial.print(s);
  Serial.flush();
}

size_t platform_read(uint8_t* buf, size_t n) {
  size_t got = 0;
  while (got < n) {
    int avail = Serial.available();
    if (avail > 0) {
      size_t want = n - got;
      size_t take = static_cast<size_t>(avail) < want ? static_cast<size_t>(avail) : want;
      got += Serial.readBytes(buf + got, take);
    }
  }
  return got;
}

uint32_t platform_millis() {
  return static_cast<uint32_t>(millis());
}

void cycles_init() {
  // ESP32 CPU cycle counter is enabled by default after boot.
}

uint32_t cycles_now() {
  return static_cast<uint32_t>(esp_cpu_get_cycle_count());
}

void platform_actuate(uint8_t channel, uint8_t intensity_pct, uint16_t /*on_ms*/) {
  uint8_t duty = static_cast<uint8_t>((static_cast<uint32_t>(intensity_pct) * 255u) / 100u);
  if (channel == 1) {
    analogWrite(kPinVib, duty);
  } else if (channel == 3) {
    analogWrite(kPinLed, duty);
  }
}

void platform_actuate_off(uint8_t channel) {
  if (channel == 1) analogWrite(kPinVib, 0);
  else if (channel == 3) analogWrite(kPinLed, 0);
}

void setup() {
  tinyml_eval_main();
}

void loop() {}
