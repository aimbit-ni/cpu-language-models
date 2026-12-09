// AUSGABE für ganze Tokens in zwei oder drei Stufen: Loss und Ableitung einer Sequenz in einem Durchgang.
// Stufe 1: Softmax über K0 häufige Tokens und GR Gruppen. Stufe 2, nur für seltene Tokens: Softmax über die S Tokens ihrer Gruppe.
// Mit U > 0 gibt es drei Stufen: erst eine von U Untergruppen, dann eines ihrer W = S / U Tokens. Das liest für ein seltenes Token viel weniger Speicher.
// Die Vektoren der Untergruppen stehen in w2 hinter denen der Tokens (Zeile GR*S + Gruppe*U + u), ebenso in b2.
// Ein Token ist hier sein Rang: 0..K0-1 direkt, danach K0 + Gruppe * S + Platz. Leere Plätze haben eine Konstante von -30.
// Die Ableitung der Stufe 2 wird nicht hier summiert, sondern als (Gruppe, Fehler, Eingabe) vermerkt: schritt_token.c rechnet sie gruppenweise.
#include <Accelerate/Accelerate.h>
#include "../cgemeinsam.h"
#include "halb.h"
#define K0 AUS_K0   // Aufteilung kommt aus ckern.py
#define GR AUS_GR
#define S AUS_S
#define U AUS_U
#define W (U ? S / (U ? U : 1) : 1)
#define E (U ? U + W : S)   // so viele Fehler vermerkt ein seltenes Token
#define K1 (K0 + GR)
typedef struct { float w[K1][D], b[K1]; } Par;
long aust_groesse(void) { return sizeof(Par) / 4; }
long aust_raenge(void) { return K0 + GR * S; }

static float softmax(float *restrict r, int n, int ziel) {   // Punktzahlen -> Wahrscheinlichkeiten, gibt log p(ziel) zurück
  float mx = -1e30f, sum = 0;
  for (int c = 0; c < n; c++) mx = r[c] > mx ? r[c] : mx;
  float lz = r[ziel] - mx;
  int c = 0;
  float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0, m = vdupq_n_f32(mx);
  for (; c + 16 <= n; c += 16) {
    float32x4x4_t v = vld1q_f32_x4(r + c);
    v.val[0] = exp_v(vsubq_f32(v.val[0], m)); v.val[1] = exp_v(vsubq_f32(v.val[1], m)); v.val[2] = exp_v(vsubq_f32(v.val[2], m)); v.val[3] = exp_v(vsubq_f32(v.val[3], m));
    s0 = vaddq_f32(s0, v.val[0]); s1 = vaddq_f32(s1, v.val[1]); s2 = vaddq_f32(s2, v.val[2]); s3 = vaddq_f32(s3, v.val[3]);
    vst1q_f32_x4(r + c, v);
  }
  sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
  for (; c < n; c++) { r[c] = exp_s(clampf(r[c] - mx, -80, 0)); sum += r[c]; }
  float f = 1 / sum;
  for (int c = 0; c < n; c++) r[c] *= f;
  return lz - logf(sum);
}
static inline int erst(int y) { return y < K0 ? y : K0 + (y - K0) / S; }
static inline void zeilen_mal(const float *w, const float *b, int z, const float *n, float *aus) {   // aus = w n + b für wenige Zeilen, ohne Umweg über Accelerate
  int r = 0;
  for (; r + 4 <= z; r += 4, w += 4 * D) {                   // vier Zeilen auf einmal teilen sich das Laden von n
    float32x4_t a[8]; for (int j = 0; j < 8; j++) a[j] = vdupq_n_f32(0);
    for (int i = 0; i < D; i += 8) {
      float32x4_t x = vld1q_f32(n + i), y = vld1q_f32(n + i + 4);
      a[0] = vfmaq_f32(a[0], x, vld1q_f32(w + i)); a[1] = vfmaq_f32(a[1], y, vld1q_f32(w + i + 4));
      a[2] = vfmaq_f32(a[2], x, vld1q_f32(w + D + i)); a[3] = vfmaq_f32(a[3], y, vld1q_f32(w + D + i + 4));
      a[4] = vfmaq_f32(a[4], x, vld1q_f32(w + 2 * D + i)); a[5] = vfmaq_f32(a[5], y, vld1q_f32(w + 2 * D + i + 4));
      a[6] = vfmaq_f32(a[6], x, vld1q_f32(w + 3 * D + i)); a[7] = vfmaq_f32(a[7], y, vld1q_f32(w + 3 * D + i + 4));
    }
    float32x4_t s = vpaddq_f32(vpaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])), vpaddq_f32(vaddq_f32(a[4], a[5]), vaddq_f32(a[6], a[7])));
    vst1q_f32(aus + r, vaddq_f32(s, vld1q_f32(b + r)));
  }
  for (; r < z; r++, w += D) aus[r] = dot(w, n, D) + b[r];
}
static inline void zeilen_dazu(const float *w, int z, const float *f, float *gn) {                    // gn += w' f
  int r = 0;
  for (; r + 8 <= z; r += 8, w += 8 * D) for (int i = 0; i < D; i += 8) {
    float32x4_t x = vld1q_f32(gn + i), y = vld1q_f32(gn + i + 4);
    for (int j = 0; j < 8; j++) { x = vfmaq_n_f32(x, vld1q_f32(w + j * D + i), f[r + j]); y = vfmaq_n_f32(y, vld1q_f32(w + j * D + i + 4), f[r + j]); }
    vst1q_f32(gn + i, x); vst1q_f32(gn + i + 4, y);
  }
  for (; r < z; r++, w += D) for (int i = 0; i < D; i++) gn[i] += f[r] * w[i];
}
// Wahrscheinlichkeiten der S Tokens einer Gruppe
static void in_gruppe(const float *n, const float *w2, const float *b2, long g, float *f) {
  if (!U) {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, S, D, 1, w2 + g * S * D, D, n, 1, 0, f, 1);
    for (int c = 0; c < S; c++) f[c] += b2[g * S + c];
    softmax(f, S, 0);
    return;
  }
  float h[U + 1]; long o = (long)GR * S + g * U;
  zeilen_mal(w2 + o * D, b2 + o, U, n, h); softmax(h, U, 0);
  for (int u = 0; u < U; u++) { float *q = f + u * W; long r = g * S + u * W; zeilen_mal(w2 + r * D, b2 + r, W, n, q); softmax(q, W, 0); for (int c = 0; c < W; c++) q[c] *= h[u]; }
}

// Zum Antworten: zieht ein Token aus der Verteilung des Netzes. n: normierter Zustand, u1, u2: gleichverteilt in [0,1). platz: K1 + S floats.
// fertig: die erste Stufe steht schon in platz (von aust_sicher).
int aust_ziehe(const float *n, const Par *p, const float *w2, const float *b2, float u1, float u2, float *platz, int fertig) {
  float *e = platz, *f = platz + K1, r;
  if (!fertig) {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, K1, D, 1, &p->w[0][0], D, n, 1, 0, e, 1);
    for (int c = 0; c < K1; c++) e[c] += p->b[c];
    softmax(e, K1, 0);
  }
  r = u1; int k = 0;
  for (; k < K1 - 1 && (r -= e[k]) >= 0; k++) {}
  if (k < K0) return k;
  int g = k - K0;
  in_gruppe(n, w2, b2, g, f);
  r = u2; k = 0;
  for (; k < S - 1 && (r -= f[k]) >= 0; k++) {}
  return K0 + g * S + k;
}
// log-Wahrscheinlichkeit eines Tokens im Netz allein, zum Prüfen
// Alle K0 + GR*S Wahrscheinlichkeiten mal a0. platz: K1 floats.
void aust_alle(const float *n, const Par *p, const float *w2, const float *b2, float a0, float *platz, float *restrict aus) {
  cblas_sgemv(CblasRowMajor, CblasNoTrans, K1, D, 1, &p->w[0][0], D, n, 1, 0, platz, 1);
  for (int c = 0; c < K1; c++) platz[c] += p->b[c];
  softmax(platz, K1, 0);
  for (int c = 0; c < K0; c++) aus[c] = a0 * platz[c];
  aus += K0;
  for (long g = 0; g < GR; g++, aus += S) {
    float f = a0 * platz[K0 + g];
    in_gruppe(n, w2, b2, g, aus);
    for (int c = 0; c < S; c++) aus[c] *= f;
  }
}
// Die k wahrscheinlichsten Tokens, absteigend: wer[], w[]. Wert eines Tokens: (a0 * p_netz + zusatz) * faktor, faktor <= 1. gz[g]: Summe von zusatz in Gruppe g.
// Eine Gruppe wird nur ausgerechnet, wenn eines ihrer Tokens noch unter die besten kommen kann. Das Ergebnis ist dasselbe wie mit allen Gruppen. platz: K1 + S + 2 * GR floats.
static inline int merke(int n, int k, float v, int32_t y, int32_t *wer, float *w) {
  if (n == k && v <= w[n - 1]) return n;
  int j = n < k ? n++ : n - 1;
  for (; j > 0 && w[j - 1] < v; j--) { w[j] = w[j - 1]; wer[j] = wer[j - 1]; }
  w[j] = v; wer[j] = y;
  return n;
}
int aust_beste(const float *n, const Par *p, const float *w2, const float *b2, float a0, const float *zusatz, const float *faktor, const float *gz, int k, float *platz, int32_t *wer, float *w) {
  float *e = platz, *f = e + K1, *grenze = f + S; int32_t *folge = (int32_t *)(grenze + GR);
  int m = 0, z = 0;
  cblas_sgemv(CblasRowMajor, CblasNoTrans, K1, D, 1, &p->w[0][0], D, n, 1, 0, e, 1);
  for (int c = 0; c < K1; c++) e[c] += p->b[c];
  softmax(e, K1, 0);
  for (int c = 0; c < K0; c++) m = merke(m, k, (a0 * e[c] + zusatz[c]) * faktor[c], c, wer, w);
  for (int g = 0; g < GR; g++) {                            // Gruppen, die noch in Frage kommen, nach ihrer Obergrenze sortiert
    float o = a0 * e[K0 + g] + gz[g];
    if (m == k && o <= w[k - 1]) continue;
    int j = z++;
    for (; j > 0 && grenze[j - 1] < o; j--) { grenze[j] = grenze[j - 1]; folge[j] = folge[j - 1]; }
    grenze[j] = o; folge[j] = g;
  }
  for (int i = 0; i < z && !(m == k && grenze[i] <= w[k - 1]); i++) {
    long r = (long)folge[i] * S; float q = a0 * e[K0 + folge[i]];
    in_gruppe(n, w2, b2, folge[i], f);
    for (int c = 0; c < S; c++) m = merke(m, k, (q * f[c] + zusatz[K0 + r + c]) * faktor[K0 + r + c], (int32_t)(K0 + r + c), wer, w);
  }
  return m;
}
// Wie sicher ist die erste Stufe? aus[0]: größte Wahrscheinlichkeit, aus[1]: Entropie. platz: K1 floats.
void aust_sicher(const float *n, const Par *p, float *platz, float *aus) {
  float mx = 0, h = 0;
  cblas_sgemv(CblasRowMajor, CblasNoTrans, K1, D, 1, &p->w[0][0], D, n, 1, 0, platz, 1);
  for (int c = 0; c < K1; c++) platz[c] += p->b[c];
  softmax(platz, K1, 0);
  for (int c = 0; c < K1; c++) { float q = platz[c]; mx = q > mx ? q : mx; if (q > 1e-12f) h -= q * logf(q); }
  aus[0] = mx; aus[1] = h;
}
float aust_log(const float *n, const Par *p, const float *w2, const float *b2, int y, float *platz) {
  float *e = platz, *f = platz + K1;
  cblas_sgemv(CblasRowMajor, CblasNoTrans, K1, D, 1, &p->w[0][0], D, n, 1, 0, e, 1);
  for (int c = 0; c < K1; c++) e[c] += p->b[c];
  float l = softmax(e, K1, erst(y));
  if (y < K0) return l;
  int g = (y - K0) / S;
  in_gruppe(n, w2, b2, g, f);
  return l + logf(f[(y - K0) % S] + 1e-30f);
}

// w2: GR*S x D, b2: GR*S. lp[t]: log p(y). platz: T * (2*D + K1 + 1) floats, gehört bis zum Ende von aust_rueck der Ausgabe.
// Vermerk: Anzahl seltener Tokens, ihre Gruppen (bei drei Stufen Gruppe * U + Untergruppe), Wahrscheinlichkeiten (je E, erst die Untergruppen) und Eingaben (je D); Platz für T Stück.
long aust_platz(long T) { return T * (2 * D + K1 + 1); }

// Eingefrorener Kern: Loss und Ableitung am Zustand in einem Durchgang, in halber Genauigkeit (halb.h, Stufe 1 aus Idee 2, Offenes Chromatin). Gelernt wird hier nichts.
// Der Kopierblick sagt erst danach, welchen Anteil das Netz am Treffer hat. Das ist nur ein Faktor je Token, deshalb wird hier gleich die Ableitung von -log p(y) gerechnet: Die Zeilen der Stufe 2 müssen so nur einmal aus dem Speicher.
// Kopie der Gewichte (aust_bereit): Stufe 1 als K1 x D und gedreht, dahinter Stufe 2. K1 muss ein Vielfaches von 64 sein.
#define GS 16.0f                                             // so stark werden die Fehler (je Token höchstens 1) angehoben
#define AUF64(z) (((z) + 63) & ~63L)
#define W2_ZEILEN ((long)GR * (S + U))
int aust_fest_geht(void) { return K1 % 64 == 0 && D % 64 == 0 && U % 8 == 0 && W % 8 == 0 && U > 0; }
long aust_fest_zahlen(void) { return 2L * K1 * D + W2_ZEILEN * D; }
void aust_bereit(long P, const Par *p, const float *w2, f16 *w) {
  h_runter((long)K1 * D, &p->w[0][0], 1, w); h_dreh(K1, D, w, D, w + (long)K1 * D, K1);
  teile(P, W2_ZEILEN, ^(long teil, long von, long bis) { h_runter((bis - von) * D, w2 + von * D, 1, w + 2L * K1 * D + von * D); });
}
static f16 *ausgerichtet(long n) { return (f16 *)(((uintptr_t)arbeit(n / 2 + 32) + 127) & ~(uintptr_t)127); }
static inline void zeilen_mal16(const f16 *w, const float *b, int z, const f16 *n, float *aus) {   // aus = w n + b, z Vielfaches von 8
  for (int r = 0; r < z; r += 8, w += 8 * D) {
    float16x8_t a[8]; for (int j = 0; j < 8; j++) a[j] = vdupq_n_f16(0);
    for (int i = 0; i < D; i += 8) { float16x8_t x = vld1q_f16(n + i); for (int j = 0; j < 8; j++) a[j] = vfmaq_f16(a[j], x, vld1q_f16(w + j * D + i)); }
    for (int l = 4; l; l /= 2) for (int j = 0; j < l; j++) a[j] = vpaddq_f16(a[2 * j], a[2 * j + 1]);
    vst1q_f32(aus + r, vaddq_f32(vcvt_f32_f16(vget_low_f16(a[0])), vld1q_f32(b + r))); vst1q_f32(aus + r + 4, vaddq_f32(vcvt_high_f32_f16(a[0]), vld1q_f32(b + r + 4)));
  }
}
static inline void zeilen_dazu16(const f16 *w, int z, const float *f, f16 *g) {                     // g += GS w' f
  for (int r = 0; r < z; r += 8, w += 8 * D) {
    f16 q[8]; h_runter(8, f + r, GS, q);
    for (int i = 0; i < D; i += 8) { float16x8_t x = vld1q_f16(g + i); for (int j = 0; j < 8; j++) x = vfmaq_n_f16(x, vld1q_f16(w + j * D + i), q[j]); vst1q_f16(g + i, x); }
  }
}
// n: normierte Zustände. lp[t]: log p(y). gn: Ableitung von -log p(y) nach n. Alles T x D
void aust_fest(long T, const float *n, const uint16_t *y, const Par *p, const float *b2, const f16 *w, float *lp, float *gn) {
  const f16 *w2 = w + 2L * K1 * D; long z = AUF64(T);
  f16 *nf = ausgerichtet(z * (3 * D + 2 * K1) + 2 * T * K1 + 64), *nT = nf + z * D, *g = nT + z * D, *ef = g + z * D, *eT = ef + z * K1; float *e = (float *)(eT + z * K1);
  h_runter(T * D, n, 1, nf); memset(nf + T * D, 0, (z - T) * D * 2);
  h_dreh(z, D, nf, D, nT, z);
  amx_an(); hmal(z, K1, D, nT, z, w + (long)K1 * D, K1, ef, K1); amx_aus();
  for (long t = 0; t < T; t++) {
    float *r = e + t * K1; const f16 *q = ef + t * K1;
    for (int i = 0; i < K1; i += 8) { float16x8_t x = vld1q_f16(q + i); vst1q_f32(r + i, vaddq_f32(vcvt_f32_f16(vget_low_f16(x)), vld1q_f32(p->b + i))); vst1q_f32(r + i + 4, vaddq_f32(vcvt_high_f32_f16(x), vld1q_f32(p->b + i + 4))); }
    lp[t] = softmax(r, K1, erst(y[t]));
    r[erst(y[t])] -= 1;
  }
  h_runter(T * K1, e, GS, ef); memset(ef + T * K1, 0, (z - T) * K1 * 2);
  h_dreh(z, K1, ef, K1, eT, z);
  amx_an(); hmal(z, D, K1, eT, z, w, D, g, D); amx_aus();
#define WO(y_, o_, r_) long g_##o_ = ((y_) - K0) / S, o_ = (long)GR * S + g_##o_ * U, r_ = g_##o_ * S + ((y_) - K0) % S / W * W
  for (long t = 0; t < T; t++) {
    if (t + 4 < T && y[t + 4] >= K0) { WO(y[t + 4], o, r); for (long i = 0; i < U * D; i += 64) __builtin_prefetch(w2 + o * D + i); for (long i = 0; i < W * D; i += 64) __builtin_prefetch(w2 + r * D + i); }
    if (y[t] < K0) continue;
    WO(y[t], o, r); int s = (y[t] - K0) % S; float f[U + W + 1];
    zeilen_mal16(w2 + o * D, b2 + o, U, nf + t * D, f); zeilen_mal16(w2 + r * D, b2 + r, W, nf + t * D, f + U);
    lp[t] += softmax(f, U, s / W) + softmax(f + U, W, s % W);
    f[s / W] -= 1; f[U + s % W] -= 1;
    zeilen_dazu16(w2 + o * D, U, f, g + t * D); zeilen_dazu16(w2 + r * D, W, f + U, g + t * D);
  }
  memset(gn, 0, T * D * 4); h_dazu(T * D, g, 1 / GS, gn);
}
void aust_vor(long T, const float *x, const uint16_t *y, const Par *p, const float *w2, const float *b2, float *lp, float *platz,
              int32_t *anzahl, int32_t *gruppe, float *fehler, float *eingabe) {
  float *n = platz, *e = n + 2 * T * D, *s = e + T * K1;
  int32_t k = 0;
  for (long t = 0; t < T; t++) s[t] = norm_vor(x + t * D, n + t * D);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, K1, D, 1, n, D, &p->w[0][0], D, 0, e, K1);
  for (long t = 0; t < T; t++) {
    float *restrict r = e + t * K1;
    for (int c = 0; c < K1; c++) r[c] += p->b[c];
    lp[t] = softmax(r, K1, erst(y[t]));
    if (y[t] < K0) continue;
    int g = (y[t] - K0) / S;
    if (eingabe) memcpy(eingabe + (long)k * D, n + t * D, D * 4);   // NULL: Stufe 2 lernt nicht
    if (U) {
      float *f = fehler + (long)k * E;
      int s = (y[t] - K0) % S, u = s / W; long o = (long)GR * S + (long)g * U, r = (long)g * S + u * W;
      zeilen_mal(w2 + o * D, b2 + o, U, n + t * D, f); zeilen_mal(w2 + r * D, b2 + r, W, n + t * D, f + U);
      lp[t] += softmax(f, U, u) + softmax(f + U, W, s % W);
      gruppe[k++] = g * U + u;
      continue;
    }
    const float *bg = b2 + (long)g * S;
    float *restrict f = fehler + (long)k * S;
    cblas_sgemv(CblasRowMajor, CblasNoTrans, S, D, 1, w2 + (long)g * S * D, D, n + t * D, 1, 0, f, 1);
    for (int c = 0; c < S; c++) f[c] += bg[c];
    lp[t] += softmax(f, S, (y[t] - K0) % S);
    gruppe[k++] = g;
  }
  *anzahl = k;
}

// gew[t]: Gewicht von log p(y) im Loss. Aus den Wahrscheinlichkeiten im Vermerk werden Fehler. gx wird aufaddiert. q NULL: nur die Ableitung am Zustand, nicht an den Gewichten.
void aust_rueck(long T, const uint16_t *y, const Par *p, const float *w2, const float *gew, float *platz, float *gx, Par *q, float *fehler) {
  float *n = platz, *gn = n + T * D, *e = gn + T * D, *s_ = e + T * K1;
  for (long t = 0; t < T; t++) {
    float *restrict r = e + t * K1;
    for (int c = 0; c < K1; c++) r[c] *= gew[t];
    r[erst(y[t])] -= gew[t];
    if (q) for (int c = 0; c < K1; c++) q->b[c] += r[c];
  }
  if (q) cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, K1, D, T, 1, e, K1, n, D, 1, &q->w[0][0], D);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, D, K1, 1, e, K1, &p->w[0][0], D, 0, gn, D);
  for (long t = 0, k = 0; t < T; t++) {
    if (y[t] >= K0) {
      float *restrict f = fehler + k++ * E;
      for (int c = 0; c < E; c++) f[c] *= gew[t];
      if (U) {
        long g = (y[t] - K0) / S; int s = (y[t] - K0) % S, u = s / W;
        f[u] -= gew[t]; f[U + s % W] -= gew[t];
        zeilen_dazu(w2 + ((long)GR * S + g * U) * D, U, f, gn + t * D); zeilen_dazu(w2 + (g * S + u * W) * D, W, f + U, gn + t * D);
        norm_rueck(n + t * D, s_[t], gn + t * D, gx + t * D);
        continue;
      }
      f[(y[t] - K0) % S] -= gew[t];
      cblas_sgemv(CblasRowMajor, CblasTrans, S, D, 1, w2 + (long)((y[t] - K0) / S) * S * D, D, f, 1, 1, gn + t * D, 1);
    }
    norm_rueck(n + t * D, s_[t], gn + t * D, gx + t * D);
  }
}
