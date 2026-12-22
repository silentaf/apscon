// PulseLex on ESP32-WROOM-32E: benchmarks the beat encoder + context model on a real
// MIT-BIH test window and checks the embedding against the PyTorch reference (TV_REC).
#include "pulselex.h"
#include "pulselex_weights.h"
#include "testvec.h"
#include <math.h>

static float toks[PL_M * PL_D], be[PL_M * PL_D], rec[PL_E];

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("PULSELEX_BEGIN");
  Serial.printf("cpu_mhz %d free_heap %u\n", getCpuFrequencyMhz(), (unsigned)ESP.getFreeHeap());
  const int R = 20;
  uint32_t t0 = micros();
  for (int r = 0; r < R; r++)
    for (int i = 0; i < PL_M; i++) { static float tl[PL_D]; pl_encode_beat(TV_BEATS + i * PL_W, 1, tl); pl_fuse_leads(tl, 1, toks + i * PL_D); }
  uint32_t t1 = micros();
  for (int r = 0; r < R; r++) pl_context(toks, TV_RPK, be, rec);
  uint32_t t2 = micros();
  double dot = 0, a = 0, b = 0, err = 0;
  for (int j = 0; j < PL_E; j++) {
    dot += rec[j] * TV_REC[j]; a += rec[j] * rec[j]; b += TV_REC[j] * TV_REC[j];
    err = fmax(err, fabs(rec[j] - TV_REC[j]));
  }
  float beat_ms = (t1 - t0) / 1000.0f / R / PL_M, ctx_ms = (t2 - t1) / 1000.0f / R;
  Serial.printf("beat_ms %.3f context_ms %.3f window_ms %.3f (M=%d beats)\n", beat_ms, ctx_ms, beat_ms * PL_M + ctx_ms, PL_M);
  Serial.printf("cosine_vs_pytorch %.6f max_abs_err %.5f\n", dot / sqrt(a * b), err);
  Serial.printf("min_free_heap %u stack_hwm %u\n", (unsigned)ESP.getMinFreeHeap(), (unsigned)uxTaskGetStackHighWaterMark(NULL));
  Serial.print("emb8 ");
  for (int j = 0; j < 8; j++) Serial.printf("%.4f ", rec[j]);
  Serial.println("\nPULSELEX_END");
}

void loop() { delay(10000); }
