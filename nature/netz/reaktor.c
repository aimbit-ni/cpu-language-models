// NETZ, Brutreaktor: ausgerechnete Blöcke wie in geloest.c, aber jeder reift für sich.
// Ein Token (Eingang n, Fehler g am Ausgang) wartet im Puffer seines Blocks. Ist der voll, wird er zu den Summen A = Summe n n', C = Summe g n' und F = Summe g g' verdichtet, erst dabei wird der Block geladen.
// Hat der Block genug neue Tokens, ist er reif und macht einen Schritt, dann beginnt C von vorn:  W -= kraft * H^-1 C S^-1 / (Tokens + k),  S und H: eigene Streuung der Eingänge und eigene Krümmung (A und F je Token),
// mit wenigen Tokens noch der Obergruppe ähnlich. k ist das Vorwissen, dass die Obergruppe schon recht hat: so viele gedachte Tokens (eigene Streuung und Krümmung je Knoten wie im Keimwald, netz/keim.c).
// Bis zur ersten Reife gilt die Matrix der Obergruppe. Obergruppen und grobe Gruppen bekommen dieselben Summen und reifen auf dieselbe Art. Ändert sich eine Gruppe, gehen alle darunter im Verhältnis k / (k + Tokens) mit.
#include <Accelerate/Accelerate.h>
#include <stdatomic.h>
#include "../cgemeinsam.h"
#include "halb.h"
#include "reaktor.h"
#define DD ((long)D * D)
#define ST 256
#define NT CblasNoTrans
#define TR CblasTrans

// Wahl, Anwenden und Summen laufen in halber Genauigkeit auf der Matrix-Einheit (halb.h). Vorher werden Eingänge, Matrizen und Fehler so malgenommen, dass nichts unter- oder überläuft.
#define HN 0.5f
#define HW 8.0f
#define HG 2.0f
#define VORAUS 12
#define AUF32(k) (((k) + 31) & ~31L)
#define PLATZ16(name, zahl) f16 *name; if (posix_memalign((void **)&name, 128, (size_t)(zahl) * 2)) abort()
static inline void hol(const float *a) { for (int l = 0; l < D; l += 32) __builtin_prefetch(a + l); }   // Zeile schon holen: Die Tokens eines Blocks liegen weit verstreut im Speicher
static inline int reif(const Stufe *s, long i) { return s->nw[i] > s->nc[i]; }
#define GEDACHT(s, i) ((s)->k * exp((s)->lk[i]))
static inline int soweit(const Stufe *s, long i) { return s->nc[i] >= s->erste && s->nc[i] > 0 && s->nc[i] >= s->wachs * (s->nw[i] - s->nc[i]); }

// ---- Wahl: erst die grobe Gruppe, dann unter allen ihren Blöcken auf einmal (die Obergruppen dazwischen dienen nur dem Glätten, rea_wer und rea_vor fragen sie nicht), immer der nächste Mittelpunkt, mit Ausgleich für zu volle Gruppen (wie in bloecke.c). Der Raum, in dem gemessen wird, steckt fertig in z und b.
static int groesster(const f16 *restrict a, const float *restrict b, long n) {   // Stelle der größten Summe a / HN + b, n: Vielfaches von 32, b dahinter aufgefüllt
  float32x4_t m[4]; uint32x4_t w[4], j = {0, 1, 2, 3}, z = vdupq_n_u32(4); const float f = 1 / HN;
  for (int q = 0; q < 4; q++) { m[q] = vdupq_n_f32(-1e30f); w[q] = vdupq_n_u32(0); }
  for (long i = 0; i < n; i += 16) {
    float16x8_t x = vld1q_f16(a + i), y = vld1q_f16(a + i + 8); float32x4_t v[4] = {vcvt_f32_f16(vget_low_f16(x)), vcvt_high_f32_f16(x), vcvt_f32_f16(vget_low_f16(y)), vcvt_high_f32_f16(y)};
    for (int q = 0; q < 4; q++) { v[q] = vfmaq_n_f32(vld1q_f32(b + i + 4 * q), v[q], f); uint32x4_t g = vcgtq_f32(v[q], m[q]); m[q] = vbslq_f32(g, v[q], m[q]); w[q] = vbslq_u32(g, j, w[q]); j = vaddq_u32(j, z); }
  }
  for (int q = 1; q < 4; q++) { uint32x4_t g = vcgtq_f32(m[q], m[0]); m[0] = vbslq_f32(g, m[q], m[0]); w[0] = vbslq_u32(g, w[q], w[0]); }
  int t = 0; for (int q = 1; q < 4; q++) if (m[0][q] > m[0][t]) t = q;
  return (int)w[0][t];
}
static void richte(const Rea *r, int t, long g) {   // z und b aus Mittelpunkt, Ausgleich und Raum: größtes z x + b = kleinster Abstand
  const Stufe *s = r->s + t; float *z = s->z + g * D; const float *m = s->mz + g * D;
  cblas_sgemv(CblasRowMajor, NT, D, D, 1, r->q, D, m, 1, 0, z, 1);
  s->b[g] = s->mb[g] - 0.5f * dot(m, z, D);
}

// Wahl und Matrizen so bereitlegen, wie rea_vor sie braucht: nach jeder Änderung des Baums oder der Matrizen von außen
static void halbiere(const Stufe *s, long g, f16 *t) { h_runter(DD, s->w + g * DD, HW, t); h_dreh(D, D, t, D, s->h + g * DD, D); }   // t: Platz D x D
void rea_bereit(long P, const Rea *r) {
  for (int t = 0; t < 3; t += 2) {
    const Stufe *s = r->s + t; long oben = t ? r->f[0] : 1, k = t ? r->f[1] * r->f[2] : r->f[0], kv = AUF32(k);
    teile(P, oben, ^(long p, long von, long bis) {
      for (long g = von; g < bis; g++) {
        f16 *zh = s->zh + g * D * kv; float *bh = s->bh + g * kv; memset(zh, 0, D * kv * 2);
        for (long j = 0; j < kv; j++) bh[j] = j < k ? s->b[g * k + j] : -1e30f;
        for (long j = 0; j < k; j++) for (int d = 0; d < D; d++) zh[d * kv + j] = (f16)s->z[(g * k + j) * D + d];
      }
    });
  }
  for (int t = 1; t < 3; t++) { const Stufe *s = r->s + t; teile(P, s->n, ^(long p, long von, long bis) { PLATZ16(q, DD); for (long g = von; g < bis; g++) if (t == 1 || reif(s, g)) halbiere(s, g, q); free(q); }); }
}
// Welches Kind der Gruppe g einer Stufe ist für m <= ST Tokens (Zeilen von x, Platz für ST) das nächste? xt: ST x D, e: ST x AUF32(k)
static void naechstes(const Stufe *s, long g, long k, long m, const f16 *x, f16 *xt, f16 *e, int32_t *wer) {
  long mv = AUF32(m), kv = AUF32(k);
  h_dreh(mv, D, x, D, xt, ST);
  amx_an(); hmal(mv, kv, D, xt, ST, s->zh + g * D * kv, kv, e, kv); amx_aus();
  for (long i = 0; i < m; i++) wer[i] = groesster(e + i * kv, s->bh + g * kv, kv);
}
// Verteilt m Tokens (Zeilen von x, Platz für AUF32(m)) auf die k Kinder der Gruppe g einer Stufe. ord[anf[j] .. anf[j + 1] - 1]: Zeilen des Kindes j. wer: Platz für m
static void verteile(const Stufe *s, long g, long k, long m, const f16 *x, f16 *xt, f16 *e, int32_t *wer, int32_t *ord, int32_t *anf) {
  memset(anf, 0, (k + 1) * 4);
  if (k == 1) { for (long i = 0; i < m; i++) ord[i] = (int32_t)i; anf[1] = (int32_t)m; return; }
  for (long a = 0; a < m; a += ST) naechstes(s, g, k, a + ST < m ? ST : m - a, x + a * D, xt, e, wer + a);
  for (long i = 0; i < m; i++) anf[wer[i] + 1]++;
  for (long j = 0; j < k; j++) anf[j + 1] += anf[j];
  for (long i = 0; i < m; i++) ord[anf[wer[i]]++] = (int32_t)i;
  for (long j = k; j > 0; j--) anf[j] = anf[j - 1];
  anf[0] = 0;
}
// aus += W n, dabei wird gleich gewählt. Gewählt wird nach ruf, gerechnet mit n (oft derselbe Vektor). Danach steht in liste[ab[e] .. ab[e + 1] - 1], wer zu Block e gehört.
// Erst die grobe Gruppe für alle Tokens, dann je grobe Gruppe alles Übrige auf einmal: So werden die Zustände nur einmal aus dem großen Speicher zusammengesucht.
// Unreife Blöcke rechnen mit der Matrix der Obergruppe und werden dafür zusammengelegt.
void rea_vor(long P, long N, const float *ruf, const float *n, const Rea *r, int32_t *ab, int32_t *liste, float *aus) {
  long E1 = r->f[0], E2 = r->f[1], E3 = r->f[2], stk = (N + ST - 1) / ST, K = E2 * E3, km = AUF32(K);
  int32_t *grob = malloc(N * 4), *h = calloc(P * E1 + E1 + 1, 4), *a0 = h + P * E1;   // h: je Kern und grobe Gruppe, wie viele Tokens und dann wohin damit
  teile(P, stk, ^(long p, long von, long bis) {
    PLATZ16(x, ST * (2 * D + AUF32(E1))); f16 *xt = x + ST * D, *e = xt + ST * D;
    for (long a = von * ST; a < bis * ST && a < N; a += ST) {
      long z = a + ST < N ? ST : N - a;
      h_runter(z * D, ruf + a * D, HN, x);
      naechstes(r->s, 0, E1, z, x, xt, e, grob + a);
      for (long i = a; i < a + z; i++) h[p * E1 + grob[i]]++;
    }
    free(x);
  });
  long s = 0; for (long c = 0; c < E1; c++) { a0[c] = (int32_t)s; for (long p = 0; p < P; p++) { long q = h[p * E1 + c]; h[p * E1 + c] = (int32_t)s; s += q; } }
  a0[E1] = (int32_t)N;
  long gr = 0; for (long c = 0; c < E1; c++) gr = a0[c + 1] - a0[c] > gr ? a0[c + 1] - a0[c] : gr;
  gr = AUF32(gr);
  teile(P, stk, ^(long p, long von, long bis) { for (long i = von * ST; i < bis * ST && i < N; i++) liste[h[p * E1 + grob[i]]++] = (int32_t)i; });
  _Atomic long z0 = 0, *hole = &z0;
  teile(P, P, ^(long p, long v_, long b_) {
    const Stufe *bl = r->s + 2;
    PLATZ16(xe, (gr + 3 * ST) * D + ST * km); f16 *ze = xe + gr * D, *zt = ze + ST * D, *ye = zt + ST * D, *pl = ye + ST * D;
    int32_t *wer = malloc((3 * gr + km + 1) * 4), *ord = wer + gr, *neu = ord + gr, *anf = neu + gr;
    for (long c; (c = atomic_fetch_add(hole, 1)) < E1;) {
      long m = a0[c + 1] - a0[c]; int32_t *l = liste + a0[c];
      for (long i = 0; i < m; i++) { if (i + VORAUS < m) hol(ruf + (long)l[i + VORAUS] * D); h_runter(D, ruf + (long)l[i] * D, HN, xe + i * D); }
      verteile(bl, c, K, m, xe, zt, pl, wer, ord, anf);
      for (long i = 0; i < m; i++) neu[i] = l[ord[i]];
      for (long e = 0; e < K; e++) ab[c * K + e] = a0[c] + anf[e];
      for (long e = 0, f; e < K; e = f) {
        long u = e / E3; int rf = reif(bl, c * K + e);
        for (f = e + 1; !rf && f < (u + 1) * E3 && !reif(bl, c * K + f);) f++;
        if (!rf && !reif(r->s + 1, c * E2 + u) && (E2 == 1 || !reif(r->s, c))) continue;   // hier ist noch nichts gelernt
        const f16 *w = rf ? bl->h + (c * K + e) * DD : r->s[1].h + (c * E2 + u) * DD;
        for (long von = anf[e]; von < anf[f]; von += ST) {
          long k = anf[f] - von < ST ? anf[f] - von : ST, kv = AUF32(k);
          for (long i = von; i < von + k; i++) {
            if (i + VORAUS < m) { hol(aus + (long)neu[i + VORAUS] * D); if (ruf != n) hol(n + (long)neu[i + VORAUS] * D); }
            if (ruf == n) memcpy(ze + (i - von) * D, xe + (long)ord[i] * D, D * 2); else h_runter(D, n + (long)neu[i] * D, HN, ze + (i - von) * D);
          }
          memset(ze + k * D, 0, (kv - k) * D * 2);
          h_dreh(kv, D, ze, D, zt, ST);
          amx_an(); hmal(kv, D, D, zt, ST, w, D, ye, D); amx_aus();
          for (long i = 0; i < k; i++) h_dazu(D, ye + i * D, 1 / (HN * HW), aus + (long)neu[von + i] * D);
        }
      }
      memcpy(l, neu, m * 4);
    }
    free(xe); free(wer);
  });
  ab[E1 * E2 * E3] = (int32_t)N;
  free(grob); free(h);
}
// Dieselbe Wahl Token für Token, langsam und einfach: für den Anfang des Baums und zum Prüfen. tiefe 1: grobe Gruppe, 2: Block
void rea_wer(long P, long N, const float *n, const Rea *r, long tiefe, int32_t *wer) {
  teile(P, N, ^(long p, long von, long bis) {
    for (long i = von; i < bis; i++) {
      long g = 0;
      for (long t = 0; t < tiefe; t++) {
        const Stufe *s = r->s + 2 * t; long k = t ? r->f[1] * r->f[2] : r->f[0], best = 0; float m = -1e30f;
        for (long j = 0; j < k && k > 1; j++) { const float *z = s->z + (g * k + j) * D; float v = dot(n + i * D, z, D) + s->b[g * k + j]; if (v > m) { m = v; best = j; } }
        g = g * k + best;
      }
      wer[i] = (int32_t)g;
    }
  });
}
// Erste Mittelpunkte: Zustände zufälliger Tokens, für die Blöcke aus ihrer groben Gruppe
void rea_anfang(long P, long N, const float *n, const Rea *r) {
  uint64_t q = 88172645463325252ull;
#define ZUF (q ^= q << 13, q ^= q >> 7, q ^= q << 17, q >> 11)
  int32_t *wer = malloc(N * 4), *liste = malloc(N * 4);
  for (int t = 0; t < 2; t++) {
    long oben = t ? r->f[0] : 1, k = t ? r->f[1] * r->f[2] : r->f[0]; int32_t *anf = calloc(oben + 2, 4); const Stufe *s = r->s + 2 * t;
    rea_wer(P, N, n, r, t, wer);
    for (long i = 0; i < N; i++) anf[wer[i] + 2]++;
    for (long g = 0; g < oben; g++) anf[g + 2] += anf[g + 1];
    for (long i = 0; i < N; i++) liste[anf[wer[i] + 1]++] = (int32_t)i;
    for (long g = 0; g < oben; g++) for (long j = 0; j < k; j++) {
      long m = anf[g + 1] - anf[g];
      memcpy(s->mz + (g * k + j) * D, m ? n + (long)liste[anf[g] + ZUF % m] * D : r->s[0].mz + g * D, D * 4);
      richte(r, 2 * t, g * k + j);
    }
    free(anf);
  }
  free(wer); free(liste);
}
// Mittelpunkte wandern zum Mittel ihrer Tokens, der Ausgleich wächst bei zu leeren und sinkt bei zu vollen Gruppen
void rea_folge(long P, const float *n, const Rea *r, const int32_t *ab, const int32_t *liste, float rate, float eta) {
  long E = r->s[2].n, E1 = r->f[0], K = r->f[1] * r->f[2];
  float *s0 = calloc(E1, D * 4), *s2 = malloc(E * D * 4); long *a0 = calloc(E1, 8), *a2 = calloc(E, 8);
  teile(P, E, ^(long p, long von, long bis) {
    for (long e = von; e < bis; e++) { float s[D] = {0}; for (long i = ab[e]; i < ab[e + 1]; i++) { const float *ni = n + (long)liste[i] * D; for (int d = 0; d < D; d++) s[d] += ni[d]; } memcpy(s2 + e * D, s, D * 4); a2[e] = ab[e + 1] - ab[e]; }
  });
  for (long e = 0; e < E; e++) { a0[e / K] += a2[e]; for (int d = 0; d < D; d++) s0[e / K * D + d] += s2[e * D + d]; }
  for (int t = 0; t < 3; t += 2) for (long g = 0; g < r->s[t].n; g++) {
    long m = t ? a2[g] : a0[g], o = t ? a0[g / K] : ab[E]; float soll = (float)(o > 0 ? o : 1) / (t ? K : E1), *z = r->s[t].mz + g * D, *su = (t ? s2 : s0) + g * D;
    r->s[t].mb[g] += eta * D * clampf((soll - m) / (soll > 1 ? soll : 1), -1, 1);
    if (m) for (int d = 0; d < D; d++) z[d] += rate * (su[d] / m - z[d]);
    richte(r, t, g);
  }
  free(s0); free(s2); free(a0); free(a2);
}

// ---- Reifen
static inline void dazu(const float *restrict x, float *restrict y, long n) { for (long i = 0; i < n; i++) y[i] += x[i]; }
static void dreh(const float *restrict a, float *restrict b) { for (int z = 0; z < D; z += 16) for (int s = 0; s < D; s += 16) for (int i = z; i < z + 16; i++) for (int j = s; j < s + 16; j++) b[j * D + i] = a[i * D + j]; }
static int teile_durch(float *m, float *b) {   // b = m^-1 b für jede Zeile von b, m: nur oberes Dreieck
  __LAPACK_int nn = D, info = 0;
  sposv_("L", &nn, &nn, m, &nn, b, &nn, &info);   // oberes Dreieck zeilenweise = unteres spaltenweise
  return (int)info;
}
// m = (A + ks * Mittel der Obergruppe) / (n + ks) + d * mittlere Diagonale. Ao, no: Summen der Obergruppe
static void mische(const float *A, double n, double ks, const float *Ao, double no, double d, float *restrict m) {
  float u = (float)(1 / (n + ks)), v = (float)(ks / (n + ks) / no), s = 0;
  for (long i = 0; i < DD; i++) m[i] = u * A[i] + v * Ao[i];
  for (int i = 0; i < D; i++) s += m[i * D + i];
  for (int i = 0; i < D; i++) m[i * D + i] += (float)d * s / D;
}
// m = A aller Tokens + k * Mittel der Gruppe darüber + etwas Diagonale: so viel weiß der Block in jeder Richtung des Eingangs
static void wissen(const Stufe *s, long g, const float *Ao, double no, float *restrict m) {
  float u = (float)((double)s->nw[g] / s->na[g]), v = (float)(GEDACHT(s, g) / no), z = 0; const float *A = s->A + g * DD;
  for (long i = 0; i < DD; i++) m[i] = u * A[i] + v * Ao[i];
  for (int i = 0; i < D; i++) z += m[i * D + i];
  for (int i = 0; i < D; i++) m[i * D + i] += 1e-3f * z / D;
}
// Schritt b = -kraft * H^-1 C (A + k Mo)^-1 (grat, nur mit einer Gruppe darüber) oder -kraft / (n + k) * H^-1 C S^-1. Ao, Fo, no: Summen der Gruppe darüber. Platz m, t: je D x D. 0: gelungen
static int loese(const Rea *r, const Stufe *s, long g, const float *Ao, const float *Fo, double no, float *m, float *t, float *b) {
  double n = s->na[g]; int grat = r->grat && Ao != s->A + g * DD; float q = (float)(-s->kraft / (grat ? 1 : s->nw[g] + GEDACHT(s, g)));
  mische(s->F + g * DD, n, r->ks, Fo, no, r->daempfung, m);
  dreh(s->C + g * DD, t);
  if (teile_durch(m, t)) return 1;
  dreh(t, b);
  if (grat) wissen(s, g, Ao, no, m); else mische(s->A + g * DD, n, r->ks, Ao, no, 1e-3, m);
  if (teile_durch(m, b)) return 1;
  for (long i = 0; i < DD; i++) b[i] *= q;
  return 0;
}
// Änderung b der Gruppe g einer Stufe geht an alle darunter weiter, wo sie selbst viel wissen weniger: b k Mo (A + k Mo)^-1 oder b k / (k + Tokens). Unreife Blöcke haben keine eigene Matrix. m: Platz 3 * D x D, bei t = 0 doppelt
static void weiter(Rea *r, int t, long g, const float *b, float *m) {
  const Stufe *s = r->s + t + 1, *o = r->s + t; long k = r->f[t + 1]; float *bm = m, *x = m + DD, *y = x + DD;
  if (r->grat) cblas_ssymm(CblasRowMajor, CblasRight, CblasUpper, D, D, (float)(1.0 / o->na[g]), o->A + g * DD, D, b, D, 0, bm, D);
  for (long i = g * k; i < (g + 1) * k; i++) {
    int rf = reif(s, i); float *restrict w = s->w + i * DD; double d = GEDACHT(s, i);
    if (t == 1 && !rf) continue;
    float f = rf ? (float)(d / (d + s->nw[i])) : 1;
    for (long j = 0; j < DD; j++) x[j] = f * b[j];
    if (rf && r->grat) {
      wissen(s, i, o->A + g * DD, o->na[g], y);
      float *restrict z = bm; float *v = x; for (long j = 0; j < DD; j++) v[j] = (float)d * z[j];
      if (teile_durch(y, x)) { atomic_fetch_add(&r->kaputt, 1); for (long j = 0; j < DD; j++) x[j] = f * b[j]; }
    }
    for (long j = 0; j < DD; j++) w[j] += x[j];
    halbiere(s, i, (f16 *)y);
    if (t == 0) weiter(r, 1, i, x, m + 3 * DD);
  }
}
// Probe auf frischem Text: C ist mit den geltenden Matrizen gemessen und enthält nur Tokens, aus denen diese Gruppe noch nicht gelernt hat. u = W - Wo ist, was sie anders macht als die Gruppe darüber (ohne eine darüber: W selbst).
// Loss(W + b u) = Loss(W) + b lin + b^2 quad / 2, lin = <u, C>, quad = Spur(F u A u') je Token * neue Tokens. Beste Verlängerung: -lin / quad. Wer zu weit ging, bleibt künftig näher an der Gruppe darüber (wie im Keimwald, netz/keim.py auslese).
static void pruefe(const Rea *r, Stufe *s, long g, const float *wo, float *m) {   // m: Platz 3 * D x D
  float *w = s->w + g * DD, *u = m, *x = m + DD, *y = x + DD; double lin = 0, quad = 0;
  for (long i = 0; i < DD; i++) u[i] = wo ? w[i] - wo[i] : w[i];
  cblas_ssymm(CblasRowMajor, CblasLeft, CblasUpper, D, D, 1, s->F + g * DD, D, u, D, 0, x, D);
  cblas_ssymm(CblasRowMajor, CblasRight, CblasUpper, D, D, 1, s->A + g * DD, D, x, D, 0, y, D);
  for (int z = 0; z < D; z++) { lin += dot(u + z * D, s->C + g * DD + z * D, D); quad += dot(u + z * D, y + z * D, D); }
  double na = s->na[g], b; quad *= r->krumm * s->nc[g] / na / na;
  s->lin[g] = lin; s->quad[g] = quad;
  b = (r->prior * s->mv - lin) / (quad + r->prior); b = b > 1 ? 1 : b < -1 ? -1 : b;
  s->lk[g] -= r->lern * b; s->lk[g] = s->lk[g] > 4 ? 4 : s->lk[g] < -4 ? -4 : s->lk[g];
  for (long i = 0; i < DD; i++) w[i] += (float)(r->streck * b) * u[i];
}
static void stufenmittel(Rea *r) {   // vor jedem Einlagern, dann ändert sich während des Einlagerns nichts daran
  for (int t = 0; t < 3; t++) {
    Stufe *s = r->s + t; double l = 0, q = 0, k = 0, z = 0;
    for (long i = 0; i < s->n; i++) if (s->quad[i] > 0) { l += s->lin[i]; q += s->quad[i]; k += s->lk[i]; z++; }
    s->mv = q > 0 ? -l / q : 0; s->mk = z ? k / z : 0;
  }
}
static void reife(Rea *r, int t, long g, float *m) {   // m: Platz 9 * D x D
  Stufe *s = r->s + t; int ja = t == 2 || (t == 1 && r->f[1] > 1 && r->grat && r->s[0].na[g / r->f[1]]); const Stufe *o = ja ? s - 1 : s; long u = ja ? g / r->f[t] : g;   // sonst gibt es keine Gruppe darüber mit eigenen Summen, dann gelten die eigenen Mittel
  float *w = s->w + g * DD, *b = m + 2 * DD;
  if (r->streck || r->lern) {
    if (reif(s, g)) pruefe(r, s, g, t == 2 ? o->w + u * DD : t == 1 && r->f[1] > 1 ? r->s[0].w + g / r->f[1] * DD : NULL, m);
    else s->lk[g] = s->mk;
  }
  if (t == 2 && !reif(s, g)) memcpy(w, o->w + u * DD, DD * 4);
  if (loese(r, s, g, o->A + u * DD, o->F + u * DD, o->na[u], m, m + DD, b)) { atomic_fetch_add(&r->kaputt, 1); if (t == 2) halbiere(s, g, (f16 *)m); }
  else { dazu(b, w, DD); if (t) halbiere(s, g, (f16 *)m); if (t < 2) weiter(r, t, g, b, m + 3 * DD); }
  memset(s->C + g * DD, 0, DD * 4); s->nc[g] = 0;
  atomic_fetch_add(&r->reife[t], 1);
}
// Puffer in die Summen des Blocks und seiner Obergruppe. m: Platz 4 * D x D + cap * D Zahlen zu 32 Bit
// A braucht volle Genauigkeit: Das Mittel der Eingänge ist groß, und S^-1 hebt gerade die kleinen Richtungen hervor.
static void verdichte(Rea *r, long e, f16 *m) {
  Stufe *s = r->s + 2, *o = r->s + 1; long k = r->voll[e], u = e / r->f[2], auch = s->na[e] < r->genug || s->nw[e] / r->cap % 4 == 0; const f16 *pn = r->puf + e * r->cap * 2 * D, *pg = pn + r->cap * D; f16 *C = m, *F = C + DD; float *A = (float *)m + DD, *x = A + DD;
  if (auch) {
    for (long i = 0; i < k * D; i += 8) { float16x8_t v = vld1q_f16(pn + i); vst1q_f32(x + i, vcvt_f32_f16(vget_low_f16(v))); vst1q_f32(x + i + 4, vcvt_high_f32_f16(v)); }
    cblas_ssyrk(CblasRowMajor, CblasUpper, TR, D, k, 1 / (HN * HN), x, D, 0, A, D);
  }
  amx_an(); hmal(D, D, k, pg, D, pn, D, C, D); if (auch) hmal(D, D, k, pg, D, pg, D, F, D); amx_aus();
  Stufe *wer[2] = {s, o}; long wo[2] = {e, u};
  for (int i = 0; i < 2; i++) { Stufe *t = wer[i]; long g = wo[i]; h_dazu(DD, C, 1 / (HN * HG), t->C + g * DD); t->nc[g] += k; t->nw[g] += k; if (auch) { dazu(A, t->A + g * DD, DD); h_dazu(DD, F, 1 / (HG * HG), t->F + g * DD); t->na[g] += k; } }
  if (r->f[1] > 1) { h_dazu(DD, C, 1 / (HN * HG), r->c0 + u * DD); r->n0[u] += k; }
  r->voll[e] = 0;
  atomic_fetch_add(&r->verdichtet, 1);
}
static void grobe(Rea *r, long c, int schluss, float *m) {   // grobe Gruppe: Summen aus ihren Obergruppen
  Stufe *s = r->s, *o = r->s + 1; long k = r->f[1]; int64_t na = 0, nc = 0, nw = 0;
  for (long u = c * k; u < (c + 1) * k; u++) { na += o->na[u]; nw += o->nw[u]; nc += r->n0[u]; }
  s->na[c] = na; s->nc[c] = nc; s->nw[c] = nw;
  if (!nc || (!schluss && !soweit(s, c))) return;
  memset(s->A + c * DD, 0, DD * 4); memset(s->F + c * DD, 0, DD * 4); memset(s->C + c * DD, 0, DD * 4);
  for (long u = c * k; u < (c + 1) * k; u++) { dazu(o->A + u * DD, s->A + c * DD, DD); dazu(o->F + u * DD, s->F + c * DD, DD); dazu(r->c0 + u * DD, s->C + c * DD, DD); memset(r->c0 + u * DD, 0, DD * 4); r->n0[u] = 0; }
  reife(r, 0, c, m);
}
#define PLATZ PLATZ16(m16, 18 * DD + 2 * r->cap * D); float *m = (float *)m16
// Neue Tokens eines Schritts einlagern. Eine Obergruppe samt ihren Blöcken gehört immer einem Kern.
void rea_fuettere(long P, const float *n, const float *g, Rea *r, const int32_t *ab, const int32_t *liste) {
  long E1 = r->f[0], E2 = r->f[1], E3 = r->f[2];
  _Atomic long z0 = 0, *h0 = &z0, z1 = 0, *h1 = &z1;
  stufenmittel(r);
  teile(P, P, ^(long p, long v_, long b_) {
    PLATZ;
    for (long u; (u = atomic_fetch_add(h1, 1)) < E1 * E2;) {
      long ende = ab[(u + 1) * E3];
      for (long e = u * E3; e < (u + 1) * E3; e++) {
        f16 *pn = r->puf + e * r->cap * 2 * D, *pg = pn + r->cap * D;
        for (long j = ab[e]; j < ab[e + 1]; j++) {
          if (j + VORAUS < ende) { hol(n + (long)liste[j + VORAUS] * D); hol(g + (long)liste[j + VORAUS] * D); }
          long i = liste[j], v = r->voll[e]++;
          h_runter(D, n + i * D, HN, pn + v * D); h_runter(D, g + i * D, HG, pg + v * D);
          if (v + 1 == r->cap) verdichte(r, e, m16);
        }
        if (soweit(r->s + 2, e)) reife(r, 2, e, m);
      }
      if (soweit(r->s + 1, u)) reife(r, 1, u, m);
    }
    free(m16);
  });
  if (E2 > 1) teile(P, P, ^(long p, long v_, long b_) { PLATZ; for (long c; (c = atomic_fetch_add(h0, 1)) < E1;) grobe(r, c, 0, m); free(m16); });
}
// Schluss: alles, was noch wartet, wird verdichtet und ausgerechnet.
void rea_schluss(long P, Rea *r) {
  stufenmittel(r);
  _Atomic long z0 = 0, *hole = &z0;
  teile(P, P, ^(long p, long v_, long b_) {
    PLATZ; long E3 = r->f[2];
    for (long c; (c = atomic_fetch_add(hole, 1)) < r->f[0];) {
      for (long u = c * r->f[1]; u < (c + 1) * r->f[1]; u++) {
        for (long e = u * E3; e < (u + 1) * E3; e++) if (r->voll[e]) verdichte(r, e, m16);
        for (long e = u * E3; e < (u + 1) * E3; e++) if (r->s[2].nc[e]) reife(r, 2, e, m);
        if (r->s[1].nc[u]) reife(r, 1, u, m);
      }
      if (r->f[1] > 1) grobe(r, c, 1, m);
    }
    free(m16);
  });
}
