// ATTENTION, kurzer Blick: große Tabellen mit einem gelernten Vektor für die letzten 2, 3, ... Tokens. Nachgeschlagen statt gerechnet.
// Gezählt wird nichts: Die Vektoren lernen mit derselben Ableitung wie der Vektor des Tokens selbst, zu dem sie addiert werden.
// Tabelle k gehört zu den letzten k+2 Tokens und hat 2^bits Zeilen. Die Zeile bestimmt eine Streuzahl, seltene Folgen teilen sich manchmal eine.
// Gelernt wird mit einer Zahl je Zeile (Summe der quadrierten Ableitungen): Wer oft vorkommt, ändert sich immer weniger.
#include <arm_neon.h>
#include "../cgemeinsam.h"
#define M1 0x9E3779B97F4A7C15ull
#define M2 0xD6E8FEB86659FD93ull

// Zeilen der Stellen ab..ab+T-1 eines Textes, der bei tok[0] beginnt: f[(t - ab) * n + k]. Vor dem Anfang steht "kein Token".
void fol_zeilen(long ab, long T, long n, long bits, const uint16_t *tok, int32_t *f) {
  for (long t = ab; t < ab + T; t++) {
    uint64_t h = (uint64_t)tok[t] + 1;
    for (long k = 0; k < n; k++) {
      h = (h ^ (h >> 29)) * M1 + (t > k ? (uint64_t)tok[t - 1 - k] + 1 : 0);
      *f++ = (int32_t)((h * M2) >> (64 - bits));
    }
  }
}
static inline void hole(const float *p) { for (int i = 0; i < D; i += 32) __builtin_prefetch(p + i, 0, 3); }
static inline void hole_w(const float *p) { for (int i = 0; i < D; i += 32) __builtin_prefetch(p + i, 1, 3); }

// Addiert zu jeder Stelle die Vektoren ihrer Folgen.
void fol_vor(long T, long n, long bits, const int32_t *f, const float *tab, float *x) {
  for (long t = 0; t < T; t++) {
    if (t + 12 < T) for (long k = 0; k < n; k++) hole(tab + ((k << bits) + f[(t + 12) * n + k]) * D);
    float *restrict xt = x + t * D;
    for (long k = 0; k < n; k++) { const float *restrict z = tab + ((k << bits) + f[t * n + k]) * D; for (int i = 0; i < D; i++) xt[i] += z[i]; }
  }
}

// Lernt aus den Ableitungen g der N Stellen. Teil `teil` von P Teilen bearbeitet nur seine eigenen Zeilen, so kommen sich die Kerne nicht in die Quere.
void fol_lerne(long teil, long P, long N, long n, long bits, const int32_t *f, const float *g, float *tab, float *v, float lr) {
  int32_t *wer = (int32_t *)arbeit(N + 16);
  for (long k = 0; k < n; k++) {
    long m = 0;
    float *tk = tab + (k << bits) * D, *vk = v + (k << bits);
    for (long i = 0; i < N; i++) { wer[m] = (int32_t)i; m += ((long)f[i * n + k] * P >> bits) == teil; }
    for (long j = 0; j < m; j++) {
      if (j + 8 < m) { long z = f[(long)wer[j + 8] * n + k]; hole_w(tk + z * D); __builtin_prefetch(vk + z, 1, 3); __builtin_prefetch(g + (long)wer[j + 8] * D, 0, 3); }
      long z = f[(long)wer[j] * n + k];
      const float *restrict gi = g + (long)wer[j] * D;
      float *restrict p = tk + z * D, s = dot(gi, gi, D) / D;
      if (s == 0) continue;
      vk[z] += s;
      s = lr / sqrtf(vk[z]);
      for (int i = 0; i < D; i++) p[i] -= s * gi[i];
    }
  }
}
