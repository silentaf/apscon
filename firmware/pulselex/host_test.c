#include <stdio.h>
#include <math.h>
#include <time.h>
#include "pulselex.h"
#include "pulselex_weights.h"
#include "testvec.h"
int main(void) {
  static float toks[PL_M * PL_D], be[PL_M * PL_D], rec[PL_E];
  clock_t t0 = clock();
  for (int r = 0; r < 100; r++) for (int i = 0; i < PL_M; i++) { static float tl[PL_D]; pl_encode_beat(TV_BEATS + i * PL_W, 1, tl); pl_fuse_leads(tl, 1, toks + i * PL_D); }
  clock_t t1 = clock();
  for (int r = 0; r < 100; r++) pl_context(toks, TV_RPK, be, rec);
  clock_t t2 = clock();
  double err = 0, nrm = 0, dot = 0, n1 = 0;
  for (int j = 0; j < PL_E; j++) { err = fmax(err, fabs(rec[j] - TV_REC[j])); dot += rec[j] * TV_REC[j]; n1 += rec[j] * rec[j]; nrm += TV_REC[j] * TV_REC[j]; }
  printf("max_abs_err %.5f cosine %.6f | %.4f ms/beat, context %.4f ms (host x86, 1 core)\n", err, dot / sqrt(n1 * nrm),
         10.0 * (t1 - t0) / CLOCKS_PER_SEC / PL_M, 10.0 * (t2 - t1) / CLOCKS_PER_SEC);
  return 0;
}
