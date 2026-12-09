// AUSGABE als ein Kern: normales Softmax über 256 Bytes, Loss und Ableitung in einem Durchgang (Matrix-Einheit).
#include <Accelerate/Accelerate.h>
#include "../cgemeinsam.h"
#define V 256
typedef struct { float w[V][D], b[V]; } Par;
long aus_groesse(void) { return sizeof(Par) / 4; }

float aus_schritt(long P, long B, long T, const float *x, const uint8_t *y, const Par *p, float *gx, Par *gp, float skala) {   // skala = 1 / Anzahl aller Tokens im Schritt
  float *verlust = calloc(P, 4);
  teile(P, B, ^(long teil, long b0, long b1) {
    Par *q = gp + teil;   // wird aufaddiert, nullen muss der Aufrufer
    long a = b0 * T, z = (b1 - b0) * T;
    float *n = malloc(z * D * 4), *s = malloc(z * 4), *e = malloc(z * V * 4), *gn = malloc(z * D * 4);
    double l = 0;
    for (long t = 0; t < z; t++) s[t] = norm_vor(x + (a + t) * D, n + t * D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, z, V, D, 1, n, D, &p->w[0][0], D, 0, e, V);
    for (long t = 0; t < z; t++) {
      float *r = e + t * V, mx = -1e30f, sum = 0;
      int ziel = y[a + t];
      for (int c = 0; c < V; c++) { r[c] += p->b[c]; mx = r[c] > mx ? r[c] : mx; }
      float lz = r[ziel] - mx;
      for (int c = 0; c < V; c++) { r[c] = exp_s(clampf(r[c] - mx, -80, 0)); sum += r[c]; }
      float f = skala / sum;
      for (int c = 0; c < V; c++) r[c] *= f;
      r[ziel] -= skala;
      for (int c = 0; c < V; c++) q->b[c] += r[c];
      l += logf(sum) - lz;
    }
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, V, D, z, 1, e, V, n, D, 1, &q->w[0][0], D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, z, D, V, 1, e, V, &p->w[0][0], D, 0, gn, D);
    memset(gx + a * D, 0, z * D * 4);
    for (long t = 0; t < z; t++) norm_rueck(n + t * D, s[t], gn + t * D, gx + (a + t) * D);
    verlust[teil] = l;
    free(n); free(s); free(e); free(gn);
  });
  float l = 0;
  for (long i = 0; i < P; i++) l += verlust[i];
  free(verlust);
  return l * skala;
}
