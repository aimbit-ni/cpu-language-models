// NETZ, Blockschicht: sehr viele kleine MLPs (Blöcke) aus festen Gewichten, jedes Token rechnet nur mit einem davon. x + MLP_e(norm(x)), e = wahl(norm(x)).
// So wächst die Zahl der Gewichte, ohne dass ein Token mehr rechnet. Sieht immer nur einen Token, der Zustand trägt den Kontext schon in sich.
// Wahl in zwei Stufen: das nächste von E1 groben Zentren, dann das nächste von dessen E2 feinen. Die Zentren sind laufende Mittelwerte ihrer Tokens (k-means, keine Ableitung),
// ein Ausgleich b macht zu volle Blöcke unattraktiver. Gelernt werden die Blöcke mit einer Zahl je Zeile wie im kurzen Blick (Summe der quadrierten Ableitungen).
#include <Accelerate/Accelerate.h>
#include <stdatomic.h>
#include "../cgemeinsam.h"
#include "bloecke.h"
#define GEW (2L * BH * D)
#define ST 256   // Tokens, die auf einmal gerechnet werden
#define MAL(TA, TB, z, s, k, A, la, B, lb, beta, Z, lz) cblas_sgemm(CblasRowMajor, TA, TB, z, s, k, 1, A, la, B, lb, beta, Z, lz)
#define NT CblasNoTrans
#define TR CblasTrans
long blk_neuronen(void) { return BH; }

void blk_sortiere(long N, const int32_t *wer, long E, int32_t *ab, int32_t *liste) {   // liste[ab[e] .. ab[e + 1] - 1]: Tokens des Blocks e
  memset(ab, 0, (E + 1) * 4);
  for (long i = 0; i < N; i++) ab[wer[i] + 1]++;
  for (long e = 0; e < E; e++) ab[e + 1] += ab[e];
  int32_t *wo = malloc(E * 4); memcpy(wo, ab, E * 4);
  for (long i = 0; i < N; i++) liste[wo[wer[i]]++] = (int32_t)i;
  free(wo);
}
static int groesster(const float *restrict a, const float *restrict b, long n) {   // Stelle der größten Summe a + b
  float m = -1e30f; for (long i = 0; i < n; i++) { float u = a[i] + b[i]; m = u > m ? u : m; }
  for (long i = 0; i < n; i++) if (a[i] + b[i] >= m) return (int)i;
  return 0;
}
static float *abzug(long P, long E, const float *z, const float *b) {              // Ausgleich minus halbe Länge zum Quadrat: damit gewinnt das nächste Zentrum
  float *v = malloc(E * 4);
  teile(P, E, ^(long p, long von, long bis) { for (long e = von; e < bis; e++) v[e] = b[e] - 0.5f * dot(z + e * D, z + e * D, D); });
  return v;
}
static void grob(long P, long N, const float *n, const Blk *k, int32_t *g) {
  float *v = abzug(P, k->E1, k->z1, k->b1);
  teile(P, (N + ST - 1) / ST, ^(long p, long von, long bis) {
    float *e = arbeit(ST * k->E1);
    for (long a = von * ST; a < bis * ST && a < N; a += ST) {
      long z = a + ST < N ? ST : N - a;
      MAL(NT, TR, z, k->E1, D, n + a * D, D, k->z1, D, 0, e, k->E1);
      for (long i = 0; i < z; i++) g[a + i] = groesster(e + i * k->E1, v, k->E1);
    }
  });
  free(v);
}
void blk_waehle(long P, long N, const float *n, const Blk *k, int32_t *wer) {
  long E2 = k->E2;
  int32_t *g = malloc(N * 4), *ab = malloc((k->E1 + 1) * 4), *liste = malloc(N * 4);
  grob(P, N, n, k, g); blk_sortiere(N, g, k->E1, ab, liste);
  float *v = abzug(P, k->E1 * E2, k->z2, k->b2);
  _Atomic long z0 = 0, *hole = &z0;
  teile(P, P, ^(long p, long von_, long bis_) {
    float *e = arbeit(ST * (E2 + D)), *xe = e + ST * E2;
    for (long c; (c = atomic_fetch_add(hole, 1)) < k->E1;) for (long a = ab[c]; a < ab[c + 1]; a += ST) {
      long z = ab[c + 1] - a < ST ? ab[c + 1] - a : ST;
      for (long i = 0; i < z; i++) memcpy(xe + i * D, n + (long)liste[a + i] * D, D * 4);
      MAL(NT, TR, z, E2, D, xe, D, k->z2 + c * E2 * D, D, 0, e, E2);
      for (long i = 0; i < z; i++) wer[liste[a + i]] = (int32_t)(c * E2 + groesster(e + i * E2, v + c * E2, E2));
    }
  });
  free(v); free(g); free(ab); free(liste);
}
// Erste Zentren: Zustände zufälliger Tokens, die feinen aus der eigenen groben Gruppe
void blk_anfang(long N, const float *n, const Blk *k) {
  uint64_t r = 88172645463325252ull;
#define ZUF (r ^= r << 13, r ^= r >> 7, r ^= r << 17, r >> 11)
  for (long c = 0; c < k->E1; c++) memcpy(k->z1 + c * D, n + (long)(ZUF % N) * D, D * 4);
  int32_t *g = malloc(N * 4), *ab = malloc((k->E1 + 1) * 4), *liste = malloc(N * 4);
  grob(8, N, n, k, g); blk_sortiere(N, g, k->E1, ab, liste);
  for (long e = 0; e < k->E1 * k->E2; e++) {
    long c = e / k->E2, m = ab[c + 1] - ab[c];
    memcpy(k->z2 + e * D, m ? n + (long)liste[ab[c] + ZUF % m] * D : k->z1 + c * D, D * 4);
  }
  free(g); free(ab); free(liste);
}
// Zentren wandern zum Mittel ihrer Tokens, der Ausgleich wächst bei zu leeren und sinkt bei zu vollen
void blk_folge(long P, const float *n, const Blk *k, const int32_t *ab, const int32_t *liste, float rate, float eta) {
  long E2 = k->E2, N = ab[k->E1 * E2];
  _Atomic long z0 = 0, *hole = &z0;
  teile(P, P, ^(long p, long von_, long bis_) {
    float s1[D], s2[D];
    for (long c; (c = atomic_fetch_add(hole, 1)) < k->E1;) {
      long e0 = c * E2, m1 = ab[e0 + E2] - ab[e0];
      memset(s1, 0, sizeof s1);
      for (long e = e0; e < e0 + E2; e++) {
        long m = ab[e + 1] - ab[e]; float soll = (float)(m1 > 0 ? m1 : 1) / E2, *z = k->z2 + e * D;
        k->b2[e] += eta * D * clampf((soll - m) / (soll > 1 ? soll : 1), -1, 1);
        if (!m) continue;
        memset(s2, 0, sizeof s2);
        for (long i = ab[e]; i < ab[e + 1]; i++) { const float *ni = n + (long)liste[i] * D; for (int d = 0; d < D; d++) s2[d] += ni[d]; }
        for (int d = 0; d < D; d++) { s1[d] += s2[d]; z[d] += rate * (s2[d] / m - z[d]); }
      }
      float soll = (float)N / k->E1, *z = k->z1 + c * D;
      k->b1[c] += eta * D * clampf((soll - m1) / soll, -1, 1);
      if (m1) for (int d = 0; d < D; d++) z[d] += rate * (s1[d] / m1 - z[d]);
    }
  });
}
// x += MLP_e(n) für jedes Token. h: N x BH, in der Reihenfolge von liste.
void blk_vor(long P, long E, const float *n, const float *w, const int32_t *ab, const int32_t *liste, float *x, float *h) {
  _Atomic long z0 = 0, *hole = &z0; long schritt = E / 400 + 1;
  teile(P, P, ^(long p, long von_, long bis_) {
    float *xe = arbeit(2 * ST * D), *ye = xe + ST * D;
    for (long a; (a = atomic_fetch_add(hole, schritt)) < E;) for (long e = a; e < a + schritt && e < E; e++) for (long von = ab[e]; von < ab[e + 1]; von += ST) {
      long k = ab[e + 1] - von < ST ? ab[e + 1] - von : ST;
      const float *w1 = w + e * GEW, *w2 = w1 + BH * D;
      float *he = h + von * BH;
      for (long j = 0; j < k; j++) memcpy(xe + j * D, n + (long)liste[von + j] * D, D * 4);
      MAL(NT, TR, k, BH, D, xe, D, w1, D, 0, he, BH);
      for (long j = 0; j < k * BH; j += 4) vst1q_f32(he + j, vmaxq_f32(vld1q_f32(he + j), vdupq_n_f32(0)));
      MAL(NT, NT, k, D, BH, he, BH, w2, D, 0, ye, D);
      for (long j = 0; j < k; j++) { float *restrict xj = x + (long)liste[von + j] * D; const float *restrict yj = ye + j * D; for (int d = 0; d < D; d++) xj[d] += yj[d]; }
    }
  });
}
// g: Ableitung am Ausgang, wird zur Ableitung am Eingang. Jeder Block lernt sofort. gw_aus: statt zu lernen nur die Ableitung der Gewichte liefern (für Tests).
void blk_rueck(long P, long E, const float *n, const float *s, const Blk *q, const int32_t *ab, const int32_t *liste, const float *h, float *g, float lr, float *gw_aus) {
  _Atomic long z0 = 0, *hole = &z0; long schritt = E / 400 + 1;
  teile(P, P, ^(long p, long von_, long bis_) {
    float *xe = arbeit(ST * (3 * D + BH) + GEW), *ge = xe + ST * D, *gn = ge + ST * D, *gh = gn + ST * D, *gw = gh + ST * BH;
    for (long a; (a = atomic_fetch_add(hole, schritt)) < E;) for (long e = a; e < a + schritt && e < E; e++) if (ab[e + 1] > ab[e]) {
      float *w1 = q->w + e * GEW, *w2 = w1 + BH * D, *v = q->v + e * 2 * BH;
      for (long von = ab[e]; von < ab[e + 1]; von += ST) {
        long k = ab[e + 1] - von < ST ? ab[e + 1] - von : ST; float beta = von > ab[e];
        const float *he = h + von * BH;
        for (long j = 0; j < k; j++) { long i = liste[von + j]; memcpy(xe + j * D, n + i * D, D * 4); memcpy(ge + j * D, g + i * D, D * 4); }
        MAL(NT, TR, k, BH, D, ge, D, w2, D, 0, gh, BH);
        for (long j = 0; j < k * BH; j += 4) vst1q_f32(gh + j, vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(gh + j)), vcgtzq_f32(vld1q_f32(he + j)))));
        MAL(NT, NT, k, D, BH, gh, BH, w1, D, 0, gn, D);
        for (long j = 0; j < k; j++) { long i = liste[von + j]; norm_rueck(n + i * D, s[i], gn + j * D, g + i * D); }
        MAL(TR, NT, BH, D, k, gh, BH, xe, D, beta, gw, D);
        MAL(TR, NT, BH, D, k, he, BH, ge, D, beta, gw + BH * D, D);
      }
      if (gw_aus) { memcpy(gw_aus + e * GEW, gw, GEW * 4); continue; }
      for (long r = 0; r < 2 * BH; r++) {
        const float *restrict gr = gw + r * D; float *restrict wr = w1 + r * D, m = dot(gr, gr, D) / D;
        if (m == 0) continue;
        v[r] += m;
        m = lr / sqrtf(v[r]);
        for (int d = 0; d < D; d++) wr[d] -= m * gr[d];
      }
    }
  });
}
