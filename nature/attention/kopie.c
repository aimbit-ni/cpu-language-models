// ATTENTION, Kopierblick: echte Attention über alle früheren Stellen, die das dort gelesene Token direkt als nächstes Token vorschlägt.
// p(y) = a0 * p_netz(y) + Summe der Gewichte aller Stellen i <= t, an denen y stand. a0 ("nichts kopieren") steht mit im Softmax.
// Schlüssel einer Stelle: Zustand davor (wer wieder in so einer Lage ist, findet, was danach kam) plus Zustand dort (worum es geht).
// Vorwärts und rückwärts in einem Durchgang. Aus der Ausgabe kommt log p_netz(y), zurück geht deren Anteil am Treffer.
#include <Accelerate/Accelerate.h>
#include "../cgemeinsam.h"
#define KD 32
#define DB 24
#define BL 128   // Zeilen je Block beim Vergleichen aller Stellen mit allen früheren
typedef struct { float q[KD][D], ka[KD][D], kb[KD][D], w0[D], dist[DB], b0; } Par;
long kop_groesse(void) { return sizeof(Par) / 4; }
#define MAL(TA, TB, z, s, k, a, X, lx, Y, ly, beta, Z, lz) cblas_sgemm(CblasRowMajor, TA, TB, z, s, k, a, X, lx, Y, ly, beta, Z, lz)
#define N CblasNoTrans
#define TR CblasTrans
#define MASKE(a, b) vreinterpretq_u32_s32(vmovl_s16(vreinterpret_s16_u16(vget_low_u16(a)))), vreinterpretq_u32_s32(vmovl_high_s16(vreinterpretq_s16_u16(a))), vreinterpretq_u32_s32(vmovl_s16(vreinterpret_s16_u16(vget_low_u16(b)))), vreinterpretq_u32_s32(vmovl_high_s16(vreinterpretq_s16_u16(b)))   // 2 x 8 kurze -> 4 x 4 lange Masken
static inline int fach(long d) { int b = (int)(2 * log2f(d + 1.0f) + 1e-4f); return b < DB ? b : DB - 1; }   // Abstand in halben Zweierpotenzen

static long grenze[DB + 1];   // Abstände des Fachs b: grenze[b] bis grenze[b + 1] - 1
static void grenzen(void *_) { long d = 0; for (int b = 0; b < DB; b++) { while (fach(d) < b) d++; grenze[b] = d; } grenze[DB] = 1L << 40; }

// Zum Antworten: Schlüssel aller bisherigen Stellen. n: Endzustände (normiert), k: Platz für T x KD Schlüssel, vor: Zustand der Stelle davor (n_vor == NULL: keine).
void kop_schluessel(long T, const float *n, const float *n_vor, const Par *p, float *k) {
  MAL(N, TR, T, KD, D, 1, n, D, &p->kb[0][0], D, 0, k, KD);
  if (n_vor) for (int c = 0; c < KD; c++) k[c] += dot(p->ka[c], n_vor, D);          // erste Stelle: Zustand davor
  if (T > 1) MAL(N, TR, T - 1, KD, D, 1, n, D, &p->ka[0][0], D, 1, k + KD, KD);
}
// Gewichte der letzten Stelle t (0..t) in a[0..t], zurück kommt das Gewicht von "nichts kopieren". Nur der Zustand n dieser Stelle zählt, Schlüssel k hat t+1 Zeilen.
float kop_gewichte(long t, const float *n, const Par *p, const float *k, float *restrict a) {
  float q[KD], mx, sum, s0 = dot(n, p->w0, D) + p->b0;
  const float f = 1.0f / sqrtf(KD);
  cblas_sgemv(CblasRowMajor, CblasNoTrans, KD, D, 1, &p->q[0][0], D, n, 1, 0, q, 1);
  cblas_sgemv(CblasRowMajor, CblasNoTrans, t + 1, KD, f, k, KD, q, 1, 0, a, 1);
  mx = s0;
  for (long i = 0; i <= t; i++) { a[i] += p->dist[fach(t - i)]; mx = a[i] > mx ? a[i] : mx; }
  float a0 = sum = exp_s(clampf(s0 - mx, -80, 0));
  for (long i = 0; i <= t; i++) sum += a[i] = exp_s(clampf(a[i] - mx, -80, 0));
  for (long i = 0; i <= t; i++) a[i] /= sum;
  return a0 / sum;
}

// tok: gelesene Tokens, y: Ziele, lpn: log p_netz(y), sk[t]: Gewicht des Ziels im Loss (0: daraus wird nichts gelernt). gx wird aufaddiert. anteil[t]: Anteil des Netzes am Treffer. g NULL: nur die Ableitung am Zustand.
float kop_schritt(long T, const float *x, const uint16_t *tok, const uint16_t *y, const Par *p, const float *lpn, float *gx, Par *g, const float *sk, float *anteil) {
  const long TZ = (T + 15) & ~15L;                         // Zeilenlänge von e
  float *n = arbeit(T * (3 * D + 1 + 4 * KD + TZ + 4) + 2 * 16 + TZ), *s = n + T * D, *q = s + T, *k = q + T * KD, *e = k + T * KD, *gq = e + T * TZ, *gk = gq + T * KD, *gn = gk + T * KD,
        *dv = gn + T * D, *e0 = dv + T + 16, *ab = e0 + T;   // ab: Ableitung je Abstand, ab[T - 1 - Abstand]
  const float f = 1.0f / sqrtf(KD);
  static dispatch_once_t einmal; dispatch_once_f(&einmal, NULL, grenzen);
  double l = 0;
  for (long t = 0; t < T; t++) s[t] = norm_vor(x + t * D, n + t * D);
  MAL(N, TR, T, KD, D, 1, n, D, &p->q[0][0], D, 0, q, KD);
  MAL(N, TR, T, KD, D, 1, n, D, &p->kb[0][0], D, 0, k, KD);
  if (T > 1) MAL(N, TR, T - 1, KD, D, 1, n, D, &p->ka[0][0], D, 1, k + KD, KD);
  for (long a = 0; a < T; a += BL) { long z = a + BL < T ? BL : T - a; MAL(N, TR, z, a + z, KD, f, q + a * KD, KD, k, KD, 0, e + a * TZ, TZ); }   // blockweise: nur was schon gelesen ist
  uint16_t *tk = (uint16_t *)(ab + T + 16);
  memset(ab, 0, (T + 16) * 4); memset(dv + T, 0, 64);
  for (long j = 0; j < T; j++) dv[j] = p->dist[fach(T - 1 - j)];
  memcpy(tk, tok, T * 2); memset(tk + T, 0, (TZ - T) * 2);
  for (long t = 0; t < T; t++) {
    float *r = e + t * TZ, *az = ab + T - 1 - t;
    const float *d = dv + T - 1 - t;
    const long m = (t + 16) & ~15L;                        // auf 16 aufgerundet, was nach t steht, fällt durch -1e9 heraus
    for (long i = t + 1; i < m; i++) r[i] = -1e9f;
    float s0 = dot(n + t * D, p->w0, D) + p->b0, mx = s0, sum, kop = 0, skala = sk[t];
    float32x4_t m0 = vdupq_n_f32(s0), m1 = m0, m2 = m0, m3 = m0;
    for (long i = 0; i < m; i += 16) {
      float32x4x4_t x = vld1q_f32_x4(r + i), y = vld1q_f32_x4(d + i);
      m0 = vmaxq_f32(m0, vaddq_f32(x.val[0], y.val[0])); m1 = vmaxq_f32(m1, vaddq_f32(x.val[1], y.val[1])); m2 = vmaxq_f32(m2, vaddq_f32(x.val[2], y.val[2])); m3 = vmaxq_f32(m3, vaddq_f32(x.val[3], y.val[3]));
    }
    mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    const uint16x8_t ziel = vdupq_n_u16(y[t]);
    const float32x4_t mv = vdupq_n_f32(mx);
    float32x4_t su0 = vdupq_n_f32(0), su1 = su0, su2 = su0, su3 = su0, ko = su0;
    for (long i = 0; i < m; i += 16) {                     // Gewichte, ihre Summe und die Summe der Treffer
      float32x4x4_t x = vld1q_f32_x4(r + i), y = vld1q_f32_x4(d + i);
      for (int j = 0; j < 4; j++) x.val[j] = exp_v(vsubq_f32(vaddq_f32(x.val[j], y.val[j]), mv));
      su0 = vaddq_f32(su0, x.val[0]); su1 = vaddq_f32(su1, x.val[1]); su2 = vaddq_f32(su2, x.val[2]); su3 = vaddq_f32(su3, x.val[3]);
      vst1q_f32_x4(r + i, x);
      uint16x8_t g0 = vceqq_u16(vld1q_u16(tk + i), ziel), g1 = vceqq_u16(vld1q_u16(tk + i + 8), ziel);
      if (vmaxvq_u16(vorrq_u16(g0, g1))) {                 // Treffer sind selten
        uint32x4_t w[4] = {MASKE(g0, g1)};
        for (int j = 0; j < 4; j++) ko = vaddq_f32(ko, vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(x.val[j]), w[j])));
      }
    }
    float a0 = exp_s(clampf(s0 - mx, -80, 0));
    sum = a0 + vaddvq_f32(vaddq_f32(vaddq_f32(su0, su1), vaddq_f32(su2, su3)));
    float inv = 1 / sum;
    a0 *= inv; kop = vaddvq_f32(ko) * inv;
    float pn = a0 * expf(lpn[t]), ges = pn + kop + 1e-30f, w = skala / ges;
    l -= skala * logf(ges);
    anteil[t] = pn / ges;
    e0[t] = skala * (a0 - anteil[t]);
    const float32x4_t f0 = vdupq_n_f32(skala * inv), f1 = vdupq_n_f32((skala - w) * inv);
    for (long i = 0; i < m; i += 16) {                     // Fehler: Gewicht minus Anteil am Treffer
      float32x4x4_t x = vld1q_f32_x4(r + i), y = vld1q_f32_x4(az + i);
      uint16x8_t g0 = vceqq_u16(vld1q_u16(tk + i), ziel), g1 = vceqq_u16(vld1q_u16(tk + i + 8), ziel);
      if (vmaxvq_u16(vorrq_u16(g0, g1))) {
        uint32x4_t w[4] = {MASKE(g0, g1)};
        for (int j = 0; j < 4; j++) x.val[j] = vmulq_f32(x.val[j], vbslq_f32(w[j], f1, f0));
      } else for (int j = 0; j < 4; j++) x.val[j] = vmulq_f32(x.val[j], f0);
      for (int j = 0; j < 4; j++) y.val[j] = vaddq_f32(y.val[j], x.val[j]);
      vst1q_f32_x4(r + i, x); vst1q_f32_x4(az + i, y);
    }
    long ende = (t / BL + 1) * BL; if (ende > T) ende = T;
    if (ende > t + 1) memset(r + t + 1, 0, (ende - t - 1) * 4);
  }
  if (g) for (int b = 0; b < DB && grenze[b] < T; b++) for (long d = grenze[b]; d < T && d < grenze[b + 1]; d++) g->dist[b] += ab[T - 1 - d];
  memset(gk, 0, T * KD * 4);
  for (long a = 0; a < T; a += BL) {
    long z = a + BL < T ? BL : T - a;
    MAL(N, N, z, KD, a + z, f, e + a * TZ, TZ, k, KD, 0, gq + a * KD, KD);
    MAL(TR, N, a + z, KD, z, f, e + a * TZ, TZ, q + a * KD, KD, 1, gk, KD);
  }
  if (g) {
    MAL(TR, N, KD, D, T, 1, gq, KD, n, D, 1, &g->q[0][0], D);
    MAL(TR, N, KD, D, T, 1, gk, KD, n, D, 1, &g->kb[0][0], D);
    if (T > 1) MAL(TR, N, KD, D, T - 1, 1, gk + KD, KD, n, D, 1, &g->ka[0][0], D);
  }
  MAL(N, N, T, D, KD, 1, gq, KD, &p->q[0][0], D, 0, gn, D);
  MAL(N, N, T, D, KD, 1, gk, KD, &p->kb[0][0], D, 1, gn, D);
  if (T > 1) MAL(N, N, T - 1, D, KD, 1, gk + KD, KD, &p->ka[0][0], D, 1, gn, D);
  for (long t = 0; t < T; t++) {
    float *restrict gt = gn + t * D;
    const float *restrict nt = n + t * D;
    for (int i = 0; i < D; i++) gt[i] += e0[t] * p->w0[i];
    if (g) { for (int i = 0; i < D; i++) g->w0[i] += e0[t] * nt[i]; g->b0 += e0[t]; }
    norm_rueck(nt, s[t], gt, gx + t * D);
  }
  return l;
}
