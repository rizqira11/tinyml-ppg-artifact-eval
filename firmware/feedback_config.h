#pragma once
// Konfigurasi umpan balik firmware: dari (mechanism, severity) ke aksi aktuator.
// File ini adalah KEPUTUSAN DESAIN, bukan hasil ukur. Isi sesuai naskah (Bab 3),
// lalu hapus baris #error di bawah. Nilai yang dipakai ikut tercetak di arena_log.txt
// sehingga konfigurasi saat pengukuran terdokumentasi.
#error "Isi feedback_config.h sesuai desain di naskah, lalu hapus baris #error ini."

#include <cstdint>
#include "generated/model_params.h"

// ---- Gerbang keputusan --------------------------------------------------------
// Aksi hanya dipicu jika probabilitas head mechanism >= ambang ini.
#define FB_MIN_CONF_MECH      0.60f
// Prediksi harus sama berturut-turut sebanyak ini (debounce antarjendela).
#define FB_DEBOUNCE_WINDOWS   2
// Jeda minimum antar aksi (ms).
#define FB_COOLDOWN_MS        3000
// Kelas mechanism yang berarti "normal / tanpa aksi" (-1 jika tidak ada).
#define FB_NO_ACTION_MECH     (-1)

// ---- Aktuator -----------------------------------------------------------------
enum FeedbackChannel : uint8_t { FB_NONE = 0, FB_VIBRATION = 1, FB_BUZZER = 2, FB_LED = 3, FB_BLE = 4 };

struct FeedbackPattern {
  uint8_t channel;      // FeedbackChannel
  uint8_t pulses;       // jumlah pulsa
  uint16_t on_ms;       // lama tiap pulsa
  uint16_t off_ms;      // jeda antarpulsa
};

// Satu pola per kelas mechanism (N_MECH = 12).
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

// Intensitas (duty PWM, %) per tingkat severity (N_SEV = 4).
static const uint8_t kSevIntensityPct[N_SEV] = {0, 40, 70, 100};

static_assert(sizeof(kMechPattern) / sizeof(kMechPattern[0]) == N_MECH, "kMechPattern harus 12 entri");
static_assert(sizeof(kSevIntensityPct) / sizeof(kSevIntensityPct[0]) == N_SEV, "kSevIntensityPct harus 4 entri");
