// Evaluation firmware harness: produces auditable on-device evidence over UART.
//
// Host UART protocol (driven by host_replay.py):
//   'I'                     -> ARENA info block (source for arena_log.txt)
//   'R' + u32 sample_idx + IN_LEN*IN_CH float32 (LE)
//                           -> single PRED line (source for firmware_replay.csv)
//   'B' + u32 n_runs        -> n_runs LAT lines on the last replayed window
//                              (source for latency_per_stage.csv, platform=mcu)
//
// Stage durations are measured with the hardware cycle counter (cycles_now())
// and converted to microseconds on the host using platform_cpu_hz().

#include <cmath>
#include <cstdio>
#include <cstring>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#if __has_include("tensorflow/lite/micro/schema/schema_generated.h")
#include "tensorflow/lite/micro/schema/schema_generated.h"
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif

#include "feedback_config.h"
#include "model_data.h"
#include "model_params.h"
#include "platform.h"

#ifndef ARENA_BYTES
#define ARENA_BYTES (64 * 1024)
#endif

// Extern-C static tensor arena so GNU ld always emits an unmangled `tensor_arena`
// symbol in linker.map regardless of whether -fdata-sections is enabled.
extern "C" {
alignas(16) uint8_t tensor_arena[ARENA_BYTES];
}

static float g_window[IN_LEN * IN_CH];  // raw float32 input window (interleaved by time step)
static char g_line[512];

namespace {

const tflite::Model* g_model;
tflite::MicroInterpreter* g_interp;
TfLiteTensor *g_in, *g_out_mech, *g_out_sev;

struct StageCycles { uint32_t pre, inv, post, fb; };

struct Decision {
  int mech, sev;
  float conf_mech, conf_sev;
  bool actuate;
};

// ---- closed-loop debounce / cooldown state
int g_last_mech = -1, g_streak = 0;
uint32_t g_last_action_ms = 0;

void write_line() { platform_write(g_line); }

int argmax_i8(const int8_t* v, int n) {
  int b = 0;
  for (int i = 1; i < n; ++i) if (v[i] > v[b]) b = i;
  return b;
}

void preprocess(const float* raw, int8_t* q) {
  for (int t = 0; t < IN_LEN; ++t) {
    for (int c = 0; c < IN_CH; ++c) {
      const float x = (raw[t * IN_CH + c] - kNormMean[c]) / kNormStd[c];
      int v = static_cast<int>(lroundf(x / IN_SCALE)) + IN_ZP;
      q[t * IN_CH + c] = static_cast<int8_t>(v < -128 ? -128 : (v > 127 ? 127 : v));
    }
  }
}

Decision postprocess() {
  Decision d;
  const int8_t* m = g_out_mech->data.int8;
  const int8_t* s = g_out_sev->data.int8;
  d.mech = argmax_i8(m, N_MECH);
  d.sev = argmax_i8(s, N_SEV);
  d.conf_mech = (m[d.mech] - MECH_ZP) * MECH_SCALE;
  d.conf_sev = (s[d.sev] - SEV_ZP) * SEV_SCALE;

  g_streak = (d.mech == g_last_mech) ? g_streak + 1 : 1;
  g_last_mech = d.mech;
  const uint32_t now = platform_millis();
  d.actuate = d.mech != FB_NO_ACTION_MECH && d.conf_mech >= FB_MIN_CONF_MECH &&
              g_streak >= FB_DEBOUNCE_WINDOWS && (now - g_last_action_ms) >= FB_COOLDOWN_MS;
  return d;
}

void feedback(const Decision& d) {
  if (!d.actuate) return;
  const FeedbackPattern& p = kMechPattern[d.mech];
  // Non-blocking actuator trigger only; pulse duration is timer-driven.
  platform_actuate(p.channel, kSevIntensityPct[d.sev], p.on_ms);
  g_last_action_ms = platform_millis();
}

bool run_pipeline(StageCycles* c, Decision* d) {
  uint32_t t0 = cycles_now();
  preprocess(g_window, g_in->data.int8);
  uint32_t t1 = cycles_now();
  if (g_interp->Invoke() != kTfLiteOk) return false;
  uint32_t t2 = cycles_now();
  *d = postprocess();
  uint32_t t3 = cycles_now();
  feedback(*d);
  uint32_t t4 = cycles_now();
  *c = {t1 - t0, t2 - t1, t3 - t2, t4 - t3};
  return true;
}

void print_dims(const char* name, const TfLiteTensor* t) {
  int n = snprintf(g_line, sizeof(g_line), "ARENA,%s_dims,", name);
  for (int i = 0; i < t->dims->size; ++i)
    n += snprintf(g_line + n, sizeof(g_line) - n, "%s%d", i ? "x" : "", t->dims->data[i]);
  snprintf(g_line + n, sizeof(g_line) - n, ",type=%d,scale=%.8e,zp=%d\n", t->type,
           static_cast<double>(t->params.scale), static_cast<int>(t->params.zero_point));
  write_line();
}

void cmd_info() {
  snprintf(g_line, sizeof(g_line),
           "ARENA,begin\nARENA,cpu_hz,%lu\nARENA,model_bytes,%u\nARENA,model_seed,%d\n"
           "ARENA,arena_configured_bytes,%u\nARENA,arena_used_bytes,%u\n"
           "ARENA,operators,%u\n",
           static_cast<unsigned long>(platform_cpu_hz()), g_model_data_len, MODEL_SEED,
           static_cast<unsigned>(ARENA_BYTES), static_cast<unsigned>(g_interp->arena_used_bytes()),
           static_cast<unsigned>(g_model->subgraphs()->Get(0)->operators()->size()));
  write_line();
  print_dims("input", g_in);
  print_dims("output_mech", g_out_mech);
  print_dims("output_sev", g_out_sev);
  snprintf(g_line, sizeof(g_line),
           "ARENA,fb_min_conf_mech,%.3f\nARENA,fb_debounce_windows,%d\nARENA,fb_cooldown_ms,%d\n"
           "ARENA,end\n",
           static_cast<double>(FB_MIN_CONF_MECH), FB_DEBOUNCE_WINDOWS, FB_COOLDOWN_MS);
  write_line();
}

void cmd_replay() {
  uint32_t idx;
  platform_read(reinterpret_cast<uint8_t*>(&idx), 4);
  platform_read(reinterpret_cast<uint8_t*>(g_window), sizeof(g_window));
  StageCycles c; Decision d;
  if (!run_pipeline(&c, &d)) { platform_write("ERR,invoke\n"); return; }
  int n = snprintf(g_line, sizeof(g_line), "PRED,%lu,%d,%d", static_cast<unsigned long>(idx), d.mech, d.sev);
  for (int i = 0; i < N_MECH; ++i) n += snprintf(g_line + n, sizeof(g_line) - n, ",%d", g_out_mech->data.int8[i]);
  for (int i = 0; i < N_SEV; ++i) n += snprintf(g_line + n, sizeof(g_line) - n, ",%d", g_out_sev->data.int8[i]);
  snprintf(g_line + n, sizeof(g_line) - n, ",%lu,%lu,%lu,%lu\n", static_cast<unsigned long>(c.pre),
           static_cast<unsigned long>(c.inv), static_cast<unsigned long>(c.post), static_cast<unsigned long>(c.fb));
  write_line();
}

void cmd_bench() {
  uint32_t runs;
  platform_read(reinterpret_cast<uint8_t*>(&runs), 4);
  for (uint32_t r = 0; r < runs; ++r) {
    StageCycles c; Decision d;
    if (!run_pipeline(&c, &d)) { platform_write("ERR,invoke\n"); return; }
    snprintf(g_line, sizeof(g_line), "LAT,%lu,%lu,%lu,%lu,%lu\n", static_cast<unsigned long>(r),
             static_cast<unsigned long>(c.pre), static_cast<unsigned long>(c.inv),
             static_cast<unsigned long>(c.post), static_cast<unsigned long>(c.fb));
    write_line();
  }
  platform_write("LAT,end\n");
}

}  // namespace

extern "C" int tinyml_eval_main() {
  platform_init();
  cycles_init();

  g_model = tflite::GetModel(g_model_data);
  static tflite::MicroMutableOpResolver<16> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddMaxPool2D();
  resolver.AddAveragePool2D();
  resolver.AddMean();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddExpandDims();
  resolver.AddSqueeze();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddMul();
  resolver.AddAdd();
  resolver.AddLogistic();
  resolver.AddPad();

  static tflite::MicroInterpreter interp(g_model, resolver, tensor_arena, ARENA_BYTES);
  g_interp = &interp;
  if (interp.AllocateTensors() != kTfLiteOk) {
    platform_write("ERR,allocate_tensors\n");
    for (;;) {}
  }
  g_in = interp.input(0);
  for (size_t i = 0; i < interp.outputs_size(); ++i) {
    TfLiteTensor* t = interp.output(i);
    const int n = t->dims->data[t->dims->size - 1];
    if (n == N_MECH) g_out_mech = t;
    else if (n == N_SEV) g_out_sev = t;
  }
  if (!g_out_mech || !g_out_sev || g_in->bytes != IN_LEN * IN_CH) {
    platform_write("ERR,shape_mismatch\n");
    for (;;) {}
  }
  platform_write("READY\n");

  for (;;) {
    uint8_t cmd;
    platform_read(&cmd, 1);
    if (cmd == 'I') cmd_info();
    else if (cmd == 'R') cmd_replay();
    else if (cmd == 'B') cmd_bench();
  }
  return 0;
}

#ifndef TINYML_EXTERNAL_ENTRY
int main() {
  return tinyml_eval_main();
}
#endif
