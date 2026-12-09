// NETZ als ein Kern: x + MLP(norm(x)) mit H ReLU-Neuronen, vorwärts und rückwärts. Sieht immer nur einen Token.
// Die Matrizen rechnet Apples Accelerate auf der Matrix-Einheit der CPU, immer für ganze Sequenzen auf einmal.
#include <Accelerate/Accelerate.h>
#include "../cgemeinsam.h"
#ifndef MLP_BREITE
#define MLP_BREITE 64   // andere Breite: Umgebungsvariable MLP_BREITE, siehe ckern.py
#endif
#define H MLP_BREITE
typedef struct { float w1[H][D], b1[H], w2[H][D]; } Par;
long netz_groesse(void) { return sizeof(Par) / 4; }
long netz_breite(void) { return H; }
long netz_matrix(int i, long *zeilen) { *zeilen = H; return i == 0 ? offsetof(Par, w1) / 4 : i == 1 ? offsetof(Par, w2) / 4 : -1; }   // Matrizen (Zeilen x D) für Muon
#define MAL(TA, TB, z, s, k, A, la, B, lb, beta, Z, lz) cblas_sgemm(CblasRowMajor, TA, TB, z, s, k, 1, A, la, B, lb, beta, Z, lz)
#define N CblasNoTrans
typedef float V __attribute__((vector_size(64), aligned(4)));
typedef int32_t VI __attribute__((vector_size(64), aligned(4)));
#define TR CblasTrans

void netz_vor(long P, long B, long T, const float *x, const Par *p, float *o, float *n, float *s, float *h) {
  teile(P, B, ^(long teil, long b0, long b1) {
    long a = b0 * T, z = (b1 - b0) * T;
    for (long t = a; t < a + z; t++) s[t] = norm_vor(x + t * D, n + t * D);
    MAL(N, TR, z, H, D, n + a * D, D, &p->w1[0][0], D, 0, h + a * H, H);
    for (long t = a; t < a + z; t++) for (int i = 0; i < H; i++) { float v = h[t * H + i] + p->b1[i]; h[t * H + i] = v > 0 ? v : 0; }
    memcpy(o + a * D, x + a * D, z * D * 4);
    MAL(N, N, z, D, H, h + a * H, H, &p->w2[0][0], D, 1, o + a * D, D);
  });
}

void netz_rueck(long P, long B, long T, const Par *p, const float *n, const float *s, const float *h, const float *g, float *gx, Par *gp) {
  teile(P, B, ^(long teil, long b0, long b1) {
    Par *q = gp + teil;   // wird aufaddiert, nullen muss der Aufrufer
    long a = b0 * T, z = (b1 - b0) * T;
    float *gh = arbeit(z * (H + D)), *gn = gh + z * H;
    MAL(N, TR, z, H, D, g + a * D, D, &p->w2[0][0], D, 0, gh, H);
    float gb[H] = {0};                                     // eigener Speicher, sonst rechnet der Compiler Zahl für Zahl
    for (long t = 0; t < z; t++) {
      const float *ht = h + (a + t) * H;
      float *r = gh + t * H;
      for (int i = 0; i < H; i += 16) {                    // von Hand mit Vektoren: der Compiler nahm hier Sprünge, das war 30-mal langsamer
        V m = (V)(*(VI *)(r + i) & (*(const V *)(ht + i) > 0.0f));
        *(V *)(r + i) = m; *(V *)(gb + i) += m;
      }
    }
    for (int i = 0; i < H; i++) q->b1[i] += gb[i];
    MAL(TR, N, H, D, z, h + a * H, H, g + a * D, D, 1, &q->w2[0][0], D);
    MAL(TR, N, H, D, z, gh, H, n + a * D, D, 1, &q->w1[0][0], D);
    MAL(N, N, z, D, H, gh, H, &p->w1[0][0], D, 0, gn, D);
    memcpy(gx + a * D, g + a * D, z * D * 4);
    for (long t = 0; t < z; t++) norm_rueck(n + (a + t) * D, s[a + t], gn + t * D, gx + (a + t) * D);
  });
}
