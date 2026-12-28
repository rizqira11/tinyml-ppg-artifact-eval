#pragma once
// Firmware closed-loop feedback configuration: maps (mechanism, severity) to actuator patterns.
// This file encodes DESIGN DECISIONS, not measured outputs. Verify all thresholds against
// your protocol, then either remove the #error guard below or compile with
// -DTINYML_FEEDBACK_CONFIGURED=1. Active settings are echoed in arena_log.txt.
#ifndef TINYML_FEEDBACK_CONFIGURED
#error "Confirm feedback_config.h settings for your target protocol, then define TINYML_FEEDBACK_CONFIGURED=1 or remove this guard."
#endif

#include <cstdint>
#include "model_params.h"

// ---- Decision gate ------------------------------------------------------------
// Trigger actuator only when mechanism confidence >= threshold.
#define FB_MIN_CONF_MECH      0.60f
// Consecutive windows with identical mechanism prediction required (debounce).
#define FB_DEBOUNCE_WINDOWS   2
// Minimum quiet interval between actuator triggers (ms).
#define FB_COOLDOWN_MS        3000
// Mechanism class index that suppresses actuation (-1 if all classes may trigger).
#define FB_NO_ACTION_MECH     (-1)

// ---- Actuator patterns --------------------------------------------------------
enum FeedbackChannel : uint8_t { FB_NONE = 0, FB_VIBRATION = 1, FB_BUZZER = 2, FB_LED = 3, FB_BLE = 4 };

struct FeedbackPattern {
  uint8_t channel;      // FeedbackChannel
  uint8_t pulses;       // pulse count
  uint16_t on_ms;       // pulse on-time (ms)
  uint16_t off_ms;      // inter-pulse gap (ms)
};

// One pattern per mechanism class (N_MECH = 12).
static const FeedbackPattern kMechPattern[N_MECH] = {
  {FB_VIBRATION, 1, 200, 100},  // M01
  {FB_VIBRATION, 2, 200, 100},  // M02
  {FB_VIBRATION, 3, 200, 100},  // M03
  {FB_VIBRATION, 1, 500, 100},  // M04
  {FB_VIBRATION, 2, 500, 100},  // M05
  {FB_VIBRATION, 3, 500, 100},  // M06
  {FB_BUZZER,    1, 200, 100},  // M07
  {FB_BUZZER,    2, 200, 100},  // M08
  {FB_BUZZER,    3, 200, 100},  // M09
  {FB_LED,       1, 300, 100},  // M10
  {FB_LED,       2, 300, 100},  // M11
  {FB_LED,       3, 300, 100},  // M12
};

// PWM intensity (%) per severity level (N_SEV = 4).
static const uint8_t kSevIntensityPct[N_SEV] = {0, 40, 70, 100};

static_assert(sizeof(kMechPattern) / sizeof(kMechPattern[0]) == N_MECH, "kMechPattern must have N_MECH entries");
static_assert(sizeof(kSevIntensityPct) / sizeof(kSevIntensityPct[0]) == N_SEV, "kSevIntensityPct must have N_SEV entries");
