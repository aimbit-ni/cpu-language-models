// NETZ, MLP wie nano.c, aber nur vorwärts und in halber Genauigkeit auf der Matrix-Einheit (halb.h): für einen Kern, der nicht mehr lernt. Aufbau aus Idee 5 (Netzhautwellen).
#include "../cgemeinsam.h"
#include "halb.h"
#ifndef MLP_BREITE
#define MLP_BREITE 64
#endif
#define H MLP_BREITE
typedef struct { float w1[H][D], b1[H], w2[H][D]; } Par;                 // wie in nano.c
typedef struct { f16 w1t[D][H], w2[H][D]; float b1[H]; } __attribute__((aligned(128))) Fest;
long fest_bytes(void) { return sizeof(Fest); }
void fest_packe(const float *p_, void *w_) {                              // Gewichte einer Schicht umwandeln, w auf 128 Bytes ausgerichtet
  const Par *p = (const Par *)p_; Fest *w = w_;
  h_runter((long)H * D, &p->w1[0][0], 1, &w->w2[0][0]); h_dreh(H, D, &w->w2[0][0], D, &w->w1t[0][0], H);
  h_runter((long)H * D, &p->w2[0][0], 1, &w->w2[0][0]); memcpy(w->b1, p->b1, sizeof p->b1);
}
void fest_vor(long T, const float *x, const void *w_, float *o) {         // o = x + MLP(norm(x))
  const Fest *w = w_; const long TP = (T + 63) & ~63L;
  f16 *n = (f16 *)(((uintptr_t)arbeit(TP * D + TP * H / 2 + 32) + 127) & ~(uintptr_t)127), *nt = n + TP * D, *ht = n + 2 * TP * D;   // n wird danach für das Ergebnis benutzt
  for (long t = 0; t < T; t++) h_runter(D, x + t * D, 1.0f / sqrtf(dot(x + t * D, x + t * D, D) / D + 1e-5f), n + t * D);
  memset(n + T * D, 0, (TP - T) * D * 2);
  h_dreh(TP, D, n, D, nt, TP);
  amx_an(); hmal(H, TP, D, &w->w1t[0][0], H, nt, TP, ht, TP); amx_aus();
  for (long i = 0; i < H; i++) {
    const float16x8_t b = vdupq_n_f16((f16)w->b1[i]), null = vdupq_n_f16(0);
    for (long t = 0; t < TP; t += 8) vst1q_f16(ht + i * TP + t, vmaxq_f16(vaddq_f16(vld1q_f16(ht + i * TP + t), b), null));
  }
  amx_an(); hmal(TP, D, H, ht, TP, &w->w2[0][0], D, n, D); amx_aus();
  memcpy(o, x, T * D * 4);
  h_dazu(T * D, n, 1, o);
}
