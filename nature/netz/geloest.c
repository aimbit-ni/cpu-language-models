// NETZ, ausgerechnete Blöcke: jeder Block ist eine feste Matrix W_e (D x D), die den Endzustand eines Tokens verschiebt: n + W_e n. Welcher Block dran ist, sagt die Wahl in bloecke.c.
// W_e wird nicht in kleinen Schritten gelernt, sondern aus zwei Summen über alle Tokens des Blocks ausgerechnet:
//   A_e = Summe n n'   (welche Zustände kamen)      C_e = Summe g n'   (welcher Fehler blieb übrig, g = Ableitung des Loss nach dem Zustand)
// Gesucht ist das W mit dem kleinsten Loss in zweiter Näherung, H ist die Krümmung des Loss:  W_e (A_e + k M) = -H^-1 C_e + k W_oben M,  M = mittleres n n' der Obergruppe.
// k ist die Zahl gedachter Tokens, die für die Obergruppe sprechen: Wer wenig Text gesehen hat, bleibt bei ihr.
#include <Accelerate/Accelerate.h>
#include <stdatomic.h>
#include "../cgemeinsam.h"
#include "geloest.h"
#define DD ((long)D * D)
#define ST 256
#define NT CblasNoTrans
#define TR CblasTrans

void gel_sammle(long P, long E, const float *n, const float *g, const int32_t *ab, const int32_t *liste, float *A, float *C, int64_t *anzahl) {
  _Atomic long z0 = 0, *hole = &z0; long schritt = E / 400 + 1;
  teile(P, P, ^(long p, long v_, long b_) {
    float *xe = arbeit(2 * ST * D), *ge = xe + ST * D;
    for (long a; (a = atomic_fetch_add(hole, schritt)) < E;) for (long e = a; e < a + schritt && e < E; e++) {
      anzahl[e] += ab[e + 1] - ab[e];
      for (long von = ab[e]; von < ab[e + 1]; von += ST) {
        long k = ab[e + 1] - von < ST ? ab[e + 1] - von : ST;
        for (long j = 0; j < k; j++) { long i = liste[von + j]; memcpy(xe + j * D, n + i * D, D * 4); memcpy(ge + j * D, g + i * D, D * 4); }
        cblas_sgemm(CblasRowMajor, TR, NT, D, D, k, 1, xe, D, xe, D, 1, A + e * DD, D);
        cblas_sgemm(CblasRowMajor, TR, NT, D, D, k, 1, ge, D, xe, D, 1, C + e * DD, D);
      }
    }
  });
}
// x += (W_e n) / s, s = 1 / Effektivwert(x)
void gel_vor(long P, long E, const float *n, const float *s, const float *w, const int32_t *ab, const int32_t *liste, float *x) {
  _Atomic long z0 = 0, *hole = &z0; long schritt = E / 400 + 1;
  teile(P, P, ^(long p, long v_, long b_) {
    float *xe = arbeit(2 * ST * D), *ye = xe + ST * D;
    for (long a; (a = atomic_fetch_add(hole, schritt)) < E;) for (long e = a; e < a + schritt && e < E; e++) for (long von = ab[e]; von < ab[e + 1]; von += ST) {
      long k = ab[e + 1] - von < ST ? ab[e + 1] - von : ST;
      for (long j = 0; j < k; j++) memcpy(xe + j * D, n + (long)liste[von + j] * D, D * 4);
      cblas_sgemm(CblasRowMajor, NT, TR, k, D, D, 1, xe, D, w + e * DD, D, 0, ye, D);
      for (long j = 0; j < k; j++) { long i = liste[von + j]; float f = 1 / s[i], *restrict xi = x + i * D; const float *restrict yj = ye + j * D; for (int d = 0; d < D; d++) xi[d] += f * yj[d]; }
    }
  });
}
// Rechnet alle Blöcke aus. Je `kinder` Blöcke haben dieselbe Obergruppe (wo, mo: deren Matrix und mittleres n n'). hinv: H^-1. Rückgabe: Blöcke, bei denen das Lösen scheiterte (sie bleiben bei der Obergruppe).
long gel_loese(long P, long E, long kinder, const float *A, const float *C, const int64_t *anzahl, const float *wo, const float *mo, const float *hinv, double k, float *w) {
  _Atomic long z0 = 0, *hole = &z0, z1 = 0, *kaputt = &z1;
  teile(P, P, ^(long p, long v_, long b_) {
    double *m = malloc(DD * 8), *b = malloc(DD * 8); float *t = malloc(DD * 4), *u = malloc(DD * 4);
    for (long e; (e = atomic_fetch_add(hole, 1)) < E;) {
      const float *wp = wo + e / kinder * DD, *mp = mo + e / kinder * DD;
      memcpy(w + e * DD, wp, DD * 4);
      if (!anzahl[e]) continue;
      cblas_sgemm(CblasRowMajor, NT, NT, D, D, D, -1, hinv, D, C + e * DD, D, 0, t, D);
      cblas_sgemm(CblasRowMajor, NT, NT, D, D, D, (float)k, wp, D, mp, D, 1, t, D);
      double spur = 0;
      for (long i = 0; i < DD; i++) { m[i] = (double)A[e * DD + i] + k * mp[i]; b[i] = t[i]; }
      for (int i = 0; i < D; i++) spur += m[i * D + i];
      for (int i = 0; i < D; i++) m[i * D + i] += 1e-5 * spur / D;
      __LAPACK_int nn = D, info = 0;
      dposv_("U", &nn, &nn, m, &nn, b, &nn, &info);
      if (info) { atomic_fetch_add(kaputt, 1); continue; }
      for (long i = 0; i < DD; i++) w[e * DD + i] = (float)b[i];
    }
    free(m); free(b); free(t); free(u);
  });
  return z1;
}
