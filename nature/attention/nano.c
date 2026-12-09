// ATTENTION als ein Kern: x + Strom(norm(x)) + Treffer-Attention(norm(x)), vorwärts und rückwärts.
//
// Strom: 8 laufende gewichtete Mittelwerte für das Grobe.
// Treffer-Attention: echte Attention (Query, Key, Value, Softmax), aber nur über höchstens 16 Kandidaten. Die
//   findet sie über Fächer: 12 Bits des Zustands sind die Adresse. Kandidaten sind die letzten 4 Einträge im eigenen
//   Fach und je der neueste in den 12 Nachbarfächern (ein Bit anders). Eintrag e gehört zu Token e: sein Key kommt vom
//   Zustand davor (e-1), sein Value von e selbst. Wer wieder in so einem Zustand ist, findet also, was danach kam.
//   Punktzahl = q*k/4 + Grundwert je Kandidatenplatz + lam * (gleiche minus verschiedene Adressbits). Der letzte Teil
//   gibt den Adressbits ihr Lernsignal. Passt nichts, geht das Gewicht auf "nichts" (Punktzahl 0, Value 0).
//
// Tempo: in[t] ist die um einen Token verschobene Eingabe (halbe Kanäle vom vorigen Token) und wird gleich so abgelegt.
// Gerechnet werden nur belegte Kandidaten, im Schnitt sind das rund 2 von 16.
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include "../cgemeinsam.h"
#define GC 16
#define G (D / GC)
#define J 12
#define JN 8
#define Q 16
#define W 32
#define A (2 * Q + W)
#define EIGEN 4
#define K (EIGEN + J)
#define H (D / 2)
#ifdef ADRESSE                                             // gewachsenes Netz: Bit j liest dieselben Kanäle wie bei Breite 128 (erst 64 vom vorigen Token, dann 32 vom jetzigen)
#define JP(j) ((j) * JN < 64 ? (j) * JN : H + (j) * JN - 64)
#else
#define JP(j) ((j) * JN)
#endif
typedef struct { float key[D], kb[G], ga[D], gb[D], os[D], aw[J * JN], ab[J], bias[K], lam, qkv[A][D], aus[W][D]; } Par;
typedef struct { float *in, *s, *w, *N, *y, *u, *qkv, *r, *al; int32_t *e, *platz, *anz; } Platz;
long att_groesse(void) { return sizeof(Par) / 4; }
long att_matrix(int i, long *zeilen) { *zeilen = i ? W : A; return i == 0 ? offsetof(Par, qkv) / 4 : i == 1 ? offsetof(Par, aus) / 4 : -1; }   // Matrizen (Zeilen x D) für Muon
long att_platz(long T) { return T * (2 * D + 2 + 2 * G + J + A + W + 3 * K) + D; }   // Zwischenspeicher je Sequenz in floats, Inhalt geht nur diese Datei etwas an

static Platz platz(float *z, long T) {
  Platz p;
  p.in = z; z += (T + 1) * D; p.y = z; z += T * D; p.s = z; z += T; p.w = z; z += T * G; p.N = z; z += T * G; p.u = z; z += T * J;
  p.qkv = z; z += T * A; p.r = z; z += T * W; p.al = z; z += T * K; p.e = (int32_t *)z; p.platz = p.e + T * K; p.anz = p.platz + T * K;
  return p;
}
#define MAL(TA, TB, z, s, k, X, lx, Y, ly, beta, Z, lz) cblas_sgemm(CblasRowMajor, TA, TB, z, s, k, 1, X, lx, Y, ly, beta, Z, lz)

// Eine Kanalgruppe (16 Zahlen) und ein Adressbit (8 Zahlen) als Vektor
typedef float V __attribute__((vector_size(64), aligned(4)));
typedef float V8 __attribute__((vector_size(32), aligned(4)));
typedef int32_t VI __attribute__((vector_size(64)));
#define AN(T_, p) (*(T_ *)(p))
static inline V einsnull(V x) { return __builtin_elementwise_min(__builtin_elementwise_max(x, (V){0}), (V){0} + 1.0f); }
static inline float32x4_t falte(V a) { float32x4x4_t v; memcpy(&v, &a, 64); return vaddq_f32(vaddq_f32(v.val[0], v.val[1]), vaddq_f32(v.val[2], v.val[3])); }
static inline float summe(V a) { return vaddvq_f32(falte(a)); }

void att_vor(long P, long B, long T, const float *x_, const Par *p, const float *decay, float *o_, float *platz_) {
  teile(P, B, ^(long teil, long b0, long b1) {
    int32_t *last = (int32_t *)arbeit(((long)1 << J) + 2 * T + 1), *kette = last + (1 << J) + 1, *a = kette + T;
    kette[-1] = -1;                                        // Ende der Kette zeigt auf sich selbst
    for (long b = b0; b < b1; b++) {
      const float *x = x_ + b * T * D;
      float *o = o_ + b * T * D;
      V S[G] = {0};
      float Nl[G] = {0};
      Platz z = platz(platz_ + b * att_platz(T), T);
      memset(last, 0xFF, (size_t)4 << J);
      memset(z.in, 0, H * 4);
      for (long t = 0; t < T; t++) {
        const float *restrict xt = x + t * D;
        float *restrict i0 = z.in + (t + 1) * D, *restrict i1 = z.in + t * D + H;
        float s = z.s[t] = 1.0f / sqrtf(dot(xt, xt, D) / D + 1e-5f);
        for (int i = 0; i < H; i++) i0[i] = xt[i] * s;
        for (int i = 0; i < H; i++) i1[i] = xt[H + i] * s;
      }
      MAL(CblasNoTrans, CblasTrans, T, A, D, z.in, D, &p->qkv[0][0], D, 0, z.qkv, A);
      for (long t = 0; t < T; t++) {
        const float *in = z.in + t * D, *xt = x + t * D;
        float *y = z.y + t * D, *ot = o + t * D, *w = z.w + t * G, *N = z.N + t * G, *u = z.u + t * J, *restrict r = z.r + t * W;
        // Strom
        float32x4_t f[G];
        for (int g = 0; g < G; g++) f[g] = falte(AN(V, in + g * GC) * AN(V, p->key + g * GC));
        for (int g = 0; g < G; g += 4) vst1q_f32(w + g, vaddq_f32(vld1q_f32(p->kb + g), vpaddq_f32(vpaddq_f32(f[g], f[g + 1]), vpaddq_f32(f[g + 2], f[g + 3]))));
        for (int g = 0; g < G; g++) w[g] = exp_s(clampf(w[g], -10, 10));
        for (int g = 0; g < G; g++) N[g] = Nl[g] = Nl[g] * decay[g] + w[g];
        for (int g = 0; g < G; g++) {
          long c = g * GC;
          V i = AN(V, in + c);
          S[g] = S[g] * decay[g] + w[g] * i;
          V yg = S[g] * (1.0f / N[g]);
          AN(V, y + c) = yg;
          AN(V, ot + c) = AN(V, xt + c) + AN(V, p->os + c) * yg * einsnull(0.5f + AN(V, p->ga + c) * i + AN(V, p->gb + c));
        }
        // Adresse und belegte Kandidaten
        for (int j = 0; j < J; j += 4) {
          float32x4_t h[4];
          for (int k = 0; k < 4; k++) {
            const float *iz = in + JP(j + k), *az = p->aw + (j + k) * JN;
            h[k] = vfmaq_f32(vmulq_f32(vld1q_f32(iz), vld1q_f32(az)), vld1q_f32(iz + 4), vld1q_f32(az + 4));
          }
          vst1q_f32(u + j, vaddq_f32(vld1q_f32(p->ab + j), vpaddq_f32(vpaddq_f32(h[0], h[1]), vpaddq_f32(h[2], h[3]))));
        }
        int32_t ad = 0, *e = z.e + t * K, *pl = z.platz + t * K, n = 0;
        for (int j = 0; j < J; j++) ad |= (u[j] > 0) << j;
        a[t] = ad;
        int32_t c = last[ad];
        for (int i = 0; i < EIGEN; i++) { e[n] = c; pl[n] = i; n += c >= 0; c = kette[c]; }
        for (int j = 0; j < J; j++) { c = last[ad ^ (1 << j)]; e[n] = c; pl[n] = EIGEN + j; n += c >= 0; }
        z.anz[t] = n;
        // Softmax über die Kandidaten und "nichts"
        const float *q = z.qkv + t * A;
        float sc[K], mx = 0, sum, *al = z.al + t * K;
        for (int i = 0; i < n; i++) {
          sc[i] = 0.25f * summe(AN(V, q) * AN(V, z.qkv + (e[i] - 1) * A + Q)) + p->bias[pl[i]] + p->lam * (pl[i] < EIGEN ? J : J - 2);
          mx = sc[i] > mx ? sc[i] : mx;
        }
        sum = exp_s(clampf(-mx, -80, 0));
        for (int i = 0; i < n; i++) sum += al[i] = exp_s(clampf(sc[i] - mx, -80, 0));
        V r0 = {0}, r1 = {0};
        for (int i = 0; i < n; i++) {
          const float *v = z.qkv + e[i] * A + 2 * Q;
          al[i] /= sum;
          r0 += al[i] * AN(V, v); r1 += al[i] * AN(V, v + 16);
        }
        AN(V, r) = r0; AN(V, r + 16) = r1;
        if (t) { kette[t] = last[a[t - 1]]; last[a[t - 1]] = (int32_t)t; }
      }
      MAL(CblasNoTrans, CblasNoTrans, T, D, W, z.r, W, &p->aus[0][0], D, 1, o, D);
    }
  });
}

// Dasselbe zum Antworten: hängt n Tokens an einen laufenden Text an und merkt sich den Stand dafür. Gleiche Rechnung wie att_vor, ohne die Zwischenwerte zum Lernen.
typedef struct { V S[G]; float Nl[G], vor[H]; int32_t *last, *kette, *a; float *qkv, *in; long t, max; } Faden;
long att_faden_groesse(long max) { return sizeof(Faden) + 64 + 4 * ((1 << J) + 2 * max + 1 + max * A + (max + 1) * D); }
void *att_faden_neu(void *ort, long max) {
  Faden *f = ort;
  int32_t *i = (int32_t *)(f + 1);
  f->max = max; f->last = i; f->kette = i + (1 << J) + 1; f->a = f->kette + max; f->qkv = (float *)(f->a + max); f->in = f->qkv + max * A;
  return f;
}
void att_faden_leer(Faden *f) { memset(f->S, 0, sizeof f->S); memset(f->Nl, 0, sizeof f->Nl); memset(f->vor, 0, sizeof f->vor); memset(f->last, 0xFF, (size_t)4 << J); f->kette[-1] = -1; f->t = 0; }

void att_weiter(long n_, const float *x, const Par *p, const float *decay, float *o, Faden *f) {
  long t0 = f->t;
  float *rr = arbeit(n_ * W);
  for (long i = 0; i < n_; i++) {
    const float *restrict xt = x + i * D;
    float *restrict in = f->in + i * D;
    float s = 1.0f / sqrtf(dot(xt, xt, D) / D + 1e-5f);
    memcpy(in, f->vor, H * 4);
    for (int k = 0; k < H; k++) { f->vor[k] = xt[k] * s; in[H + k] = xt[H + k] * s; }
  }
  MAL(CblasNoTrans, CblasTrans, n_, A, D, f->in, D, &p->qkv[0][0], D, 0, f->qkv + t0 * A, A);
  for (long i = 0; i < n_; i++) {
    long t = t0 + i;
    const float *in = f->in + i * D, *xt = x + i * D, *q = f->qkv + t * A;
    float *ot = o + i * D, w[G];
    for (int g = 0; g < G; g++) w[g] = exp_s(clampf(p->kb[g] + summe(AN(V, in + g * GC) * AN(V, p->key + g * GC)), -10, 10));
    for (int g = 0; g < G; g++) {
      long c = g * GC;
      V iv = AN(V, in + c);
      f->Nl[g] = f->Nl[g] * decay[g] + w[g];
      f->S[g] = f->S[g] * decay[g] + w[g] * iv;
      V yg = f->S[g] * (1.0f / f->Nl[g]);
      AN(V, ot + c) = AN(V, xt + c) + AN(V, p->os + c) * yg * einsnull(0.5f + AN(V, p->ga + c) * iv + AN(V, p->gb + c));
    }
    int32_t ad = 0, e[K], n = 0, pl[K];
    for (int j = 0; j < J; j++) { float u = p->ab[j]; for (int k = 0; k < JN; k++) u += in[JP(j) + k] * p->aw[j * JN + k]; ad |= (u > 0) << j; }
    f->a[t] = ad;
    int32_t c = f->last[ad];
    for (int k = 0; k < EIGEN; k++) { e[n] = c; pl[n] = k; n += c >= 0; c = f->kette[c]; }
    for (int j = 0; j < J; j++) { c = f->last[ad ^ (1 << j)]; e[n] = c; pl[n] = EIGEN + j; n += c >= 0; }
    float sc[K], mx = 0, sum, al;
    for (int k = 0; k < n; k++) { sc[k] = 0.25f * summe(AN(V, q) * AN(V, f->qkv + (e[k] - 1) * A + Q)) + p->bias[pl[k]] + p->lam * (pl[k] < EIGEN ? J : J - 2); mx = sc[k] > mx ? sc[k] : mx; }
    sum = exp_s(clampf(-mx, -80, 0));
    for (int k = 0; k < n; k++) sum += sc[k] = exp_s(clampf(sc[k] - mx, -80, 0));
    V r0 = {0}, r1 = {0};
    for (int k = 0; k < n; k++) { const float *v = f->qkv + e[k] * A + 2 * Q; al = sc[k] / sum; r0 += al * AN(V, v); r1 += al * AN(V, v + 16); }
    AN(V, rr + i * W) = r0; AN(V, rr + i * W + 16) = r1;
    if (t) { f->kette[t] = f->last[f->a[t - 1]]; f->last[f->a[t - 1]] = (int32_t)t; }
  }
  MAL(CblasNoTrans, CblasNoTrans, n_, D, W, rr, W, &p->aus[0][0], D, 1, o, D);
  f->t = t0 + n_;
}

void att_rueck(long P, long B, long T, const Par *p, const float *decay, float *platz_, const float *g_, float *gx_, Par *gp_) {
  teile(P, B, ^(long teil, long b0, long b1) {
    Par *q = gp_ + teil;   // wird aufaddiert, nullen muss der Aufrufer
    float *gr = arbeit(T * (W + A + J + D) + D), *gqkv = gr + T * W, *gb = gqkv + T * A, *gin = gb + T * J;
    for (long b = b0; b < b1; b++) {
      const float *g = g_ + b * T * D;
      float *gx = gx_ + b * T * D, GN[G] = {0};
      V gs[G] = {0};
      Platz z = platz(platz_ + b * att_platz(T), T);
      // Treffer-Attention
      MAL(CblasNoTrans, CblasTrans, T, W, D, g, D, &p->aus[0][0], D, 0, gr, W);
      MAL(CblasTrans, CblasNoTrans, W, D, T, z.r, W, g, D, 1, &q->aus[0][0], D);
      memset(gqkv, 0, T * (A + J) * 4);                    // gqkv und gb liegen hintereinander
      for (long t = 0; t < T; t++) {
        const int32_t *e = z.e + t * K, *pl = z.platz + t * K, n = z.anz[t];
        if (!n) continue;
        const float *al = z.al + t * K, *u = z.u + t * J;
        V g0 = AN(V, gr + t * W), g1 = AN(V, gr + t * W + 16), qt = AN(V, z.qkv + t * A), gq = {0};
        float d[K], mittel = 0, vz[J], lsum = 0, *restrict gbt = gb + t * J;
        for (int j = 0; j < J; j++) vz[j] = u[j] > 0 ? 1 : -1;
        for (int i = 0; i < n; i++) {
          const float *v = z.qkv + e[i] * A + 2 * Q;
          d[i] = summe(g0 * AN(V, v) + g1 * AN(V, v + 16));
          mittel += al[i] * d[i];
        }
        for (int i = 0; i < n; i++) {
          float *gv = gqkv + e[i] * A + 2 * Q, *gk = gqkv + (e[i] - 1) * A + Q, *restrict gbe = gb + (e[i] - 1) * J;
          float gsc = al[i] * (d[i] - mittel), f = 0.25f * gsc, l = p->lam * gsc;
          q->bias[pl[i]] += gsc;
          q->lam += gsc * (pl[i] < EIGEN ? J : J - 2);
          AN(V, gv) += al[i] * g0; AN(V, gv + 16) += al[i] * g1;
          gq += f * AN(V, z.qkv + (e[i] - 1) * A + Q);
          AN(V, gk) += f * qt;
          // Adressbits des Kandidaten sind die eigenen, beim Nachbarfach ist genau eines gekippt
          for (int j = 0; j < J; j++) gbe[j] += l * vz[j];
          lsum += l;
          if (pl[i] >= EIGEN) gbt[pl[i] - EIGEN] -= 2 * l * vz[pl[i] - EIGEN];
        }
        for (int j = 0; j < J; j++) gbt[j] += lsum * vz[j];
        AN(V, gqkv + t * A) += gq;
      }
      MAL(CblasTrans, CblasNoTrans, A, D, T, gqkv, A, z.in, D, 1, &q->qkv[0][0], D);
      MAL(CblasNoTrans, CblasNoTrans, T, D, A, gqkv, A, &p->qkv[0][0], D, 0, gin, D);
      memset(gin + T * D, 0, H * 4);
      // Strom, Adressbits und Normierung, rückwärts durch die Zeit
      for (long t = T - 1; t >= 0; t--) {
        const float *in = z.in + t * D, *gt = g + t * D, *y = z.y + t * D, *w = z.w + t * G, *N = z.N + t * G, *u = z.u + t * J;
        float *gi = gin + t * D, gu[J], gk[G], yn[G], thr[G];
        for (int j = 0; j < J; j++) q->ab[j] += gu[j] = gb[t * J + j] * 2 * dsig(u[j]);
        for (int j = 0; j < J; j++) {
          AN(V8, gi + JP(j)) += gu[j] * AN(V8, p->aw + j * JN);
          AN(V8, q->aw + j * JN) += gu[j] * AN(V8, in + JP(j));
        }
        float32x4_t fy[G], ft[G];
        for (int c = 0; c < G; c++) {
          long k = c * GC;
          V i = AN(V, in + k), yc = AN(V, y + k), ga = AN(V, p->ga + k), os = AN(V, p->os + k), gc = AN(V, gt + k);
          V raw = 0.5f + ga * i + AN(V, p->gb + k), gyh = gc * yc, gy = gc * os * einsnull(raw);
          V gh = (V)((VI)(gyh * os) & (raw > 0.0f) & (raw < 1.0f));
          AN(V, q->os + k) += gyh * einsnull(raw); AN(V, q->ga + k) += gh * i; AN(V, q->gb + k) += gh;
          gs[c] = gs[c] * decay[c] + gy * (1.0f / N[c]);
          fy[c] = falte(gy * yc); ft[c] = falte(gs[c] * i);
          AN(V, gi + k) += gh * ga + w[c] * gs[c];
        }
        for (int c = 0; c < G; c += 4) {
          vst1q_f32(yn + c, vpaddq_f32(vpaddq_f32(fy[c], fy[c + 1]), vpaddq_f32(fy[c + 2], fy[c + 3])));
          vst1q_f32(thr + c, vpaddq_f32(vpaddq_f32(ft[c], ft[c + 1]), vpaddq_f32(ft[c + 2], ft[c + 3])));
        }
        for (int c = 0; c < G; c++) {
          GN[c] = GN[c] * decay[c] - yn[c] / N[c];
          gk[c] = w[c] > 4.6e-5f && w[c] < 22000.0f ? (GN[c] + thr[c]) * w[c] : 0;
          q->kb[c] += gk[c];
        }
        for (int c = 0; c < G; c++) { AN(V, q->key + c * GC) += gk[c] * AN(V, in + c * GC); AN(V, gi + c * GC) += gk[c] * AN(V, p->key + c * GC); }
        // Normierung von Token t: erste Kanalhälfte liegt eine Zeile weiter und ist dort schon fertig
        const float *restrict n0 = in + D, *restrict n1 = in + H, *restrict h0 = gi + D, *restrict h1 = gi + H;
        float *restrict gxt = gx + t * D, s = z.s[t], m = (dot(h0, n0, H) + dot(h1, n1, H)) / D;
        for (int i = 0; i < H; i++) gxt[i] = gt[i] + s * (h0[i] - m * n0[i]);
        for (int i = 0; i < H; i++) gxt[H + i] = gt[H + i] + s * (h1[i] - m * n1[i]);
      }
    }
  });
}
