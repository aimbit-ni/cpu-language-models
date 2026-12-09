// NETZ, Keimzentrum: Blöcke wie in geloest.c (n + W_e n), aber sie wachsen dort, wo es sich auf fremdem Text lohnt.
// Wahl: erst die nächste von E1 groben Gruppen, dann das nächste Zentrum dieser Gruppe. Abstände werden mit einem Maß M gemessen (M = Wurzel der Krümmung des Loss): (n - c)' M (n - c).
// Gespeichert ist z = M c, dann genügt n . z - c' M c / 2, und das Maß kostet je Token nichts.
// Ausgerechnet wird ein Block aus drei Summen über seine Tokens, g ist die Ableitung des Loss nach dem Zustand:
//   A = Summe n n'   C = Summe g n' (nur dieser Runde)   F = Summe g g' (eigene Krümmung, nicht die gemeinsame wie in geloest.c)
#include <Accelerate/Accelerate.h>
#include <stdatomic.h>
#include "../cgemeinsam.h"
#include "bloecke.h"
#include "halb.h"
#include "keim.h"
#define DD ((long)D * D)
#define ST 256
#define DIAG 1e-2f
#define NT CblasNoTrans
#define TR CblasTrans
#define MAL(TA, TB, z, s, k, a, A, la, B, lb, beta, Z, lz) cblas_sgemm(CblasRowMajor, TA, TB, z, s, k, a, A, la, B, lb, beta, Z, lz)

static inline long bester(const float *restrict a, long n) {
  float m = -1e30f; for (long i = 0; i < n; i++) m = a[i] > m ? a[i] : m;
  for (long i = 0; i < n; i++) if (a[i] >= m) return i;
  return 0;
}
// Wahl, Anwenden und Summen laufen in halber Genauigkeit (halb.h). HW, HN: Matrizen und Zustände werden vorher damit malgenommen, damit nichts unter- oder überläuft
#define HW 8.0f
#define HN 0.5f
static inline void hol(const float *a) { for (int l = 0; l < D; l += 32) __builtin_prefetch(a + l); }   // Zeile schon holen, sie wird gleich gebraucht. Die Tokens eines Blocks liegen weit verstreut im Speicher
#define VORAUS 12
#define PLATZ16(name, zahl) f16 *name; if (posix_memalign((void **)&name, 128, (size_t)(zahl) * 2)) abort()
void keim_zentren(long G, const int32_t *ab, const float *z, f16 *h) {   // G Gruppen von Zentren (Zeilen ab[c] .. ab[c + 1] - 1 von z) nach h: jede gedreht und auf 32 aufgefüllt
  for (long c = 0; c < G; c++) {
    long m = ab[c + 1] - ab[c], mv = RUND32(m); memset(h, 0, D * mv * 2);
    for (long j = 0; j < m; j++) for (int d = 0; d < D; d++) h[d * mv + j] = (f16)z[(ab[c] + j) * D + d];
    h += D * mv;
  }
}
// Nähe von k Tokens (in xe, D breit, höchstens ST) zu m Zentren: e (k x RUND32(m)) = Skalarprodukt + Abzug. xt, r: Platz
static void naehe(long k, long m, f16 *xe, f16 *xt, f16 *r, const f16 *z, const float *v, float *e) {
  long kv = RUND32(k), mv = RUND32(m);
  memset(xe + k * D, 0, (kv - k) * D * 2);
  h_dreh(kv, D, xe, D, xt, ST);
  amx_an(); hmal(kv, mv, D, xt, ST, z, mv, r, mv); amx_aus();
  for (long i = 0; i < k; i++) { memcpy(e + i * mv, v, m * 4); memset(e + i * mv + m, 0, (mv - m) * 4); h_dazu(mv, r + i * mv, 1 / HN, e + i * mv); }
}
void keim_waehle(long P, long N, const float *n, const Keim *k, int32_t *wer, float *p) {
  long E1 = k->E1, gr = E1, top = k->top, *o2 = malloc((E1 + 1) * sizeof(long)); o2[0] = 0;
  for (long c = 0; c < E1; c++) { long m = k->ab[c + 1] - k->ab[c]; gr = m > gr ? m : gr; o2[c + 1] = o2[c] + D * RUND32(m); }
  int32_t *g = malloc(N * 4), *ab = malloc((E1 + 1) * 4), *liste = malloc(N * 4); gr = RUND32(gr);
  teile(P, (N + ST - 1) / ST, ^(long p_, long von, long bis) {
    PLATZ16(xe, 2 * ST * D + ST * gr); f16 *xt = xe + ST * D, *r = xt + ST * D; float *e = arbeit(ST * gr);
    for (long a = von * ST; a < bis * ST && a < N; a += ST) {
      long z = a + ST < N ? ST : N - a;
      h_runter(z * D, n + a * D, HN, xe);
      naehe(z, E1, xe, xt, r, k->z1, k->v1, e);
      for (long i = 0; i < z; i++) g[a + i] = (int32_t)bester(e + i * RUND32(E1), E1);
    }
    free(xe);
  });
  blk_sortiere(N, g, E1, ab, liste);
  _Atomic long z0 = 0, *hole = &z0; long teile2 = (N + ST - 1) / ST + E1;
  int32_t *tc = malloc(teile2 * 4), *ta = malloc(teile2 * 4); long t2 = 0;                  // Aufgaben: Gruppe und erste Stelle in liste, damit eine große Gruppe niemanden aufhält
  for (long c = 0; c < E1; c++) for (long a = ab[c]; a < ab[c + 1]; a += ST) { tc[t2] = (int32_t)c; ta[t2++] = (int32_t)a; }
  teile(P, P, ^(long p_, long von_, long bis_) {
    PLATZ16(xe, 2 * ST * D + ST * gr); f16 *xt = xe + ST * D, *rr = xt + ST * D; float *e = arbeit(ST * gr);
    for (long t_; (t_ = atomic_fetch_add(hole, 1)) < t2;) {
      long c = tc[t_], a = ta[t_], o = k->ab[c], m = k->ab[c + 1] - o, z = ab[c + 1] - a < ST ? ab[c + 1] - a : ST;
      for (long i = 0; i < z; i++) { if (a + i + VORAUS < N) hol(n + (long)liste[a + i + VORAUS] * D); h_runter(D, n + (long)liste[a + i] * D, HN, xe + i * D); }
      naehe(z, m, xe, xt, rr, k->z2 + o2[c], k->v2 + o, e);
      for (long i = 0; i < z; i++) {
        float *r = e + i * RUND32(m), erst = 0, sum = 0, q[top]; long t = liste[a + i];
        for (long j = 0; j < top; j++) {
          long b = bester(r, m);
          if (!j) erst = r[b];
          q[j] = j < m ? exp_s(clampf((r[b] - erst) / k->tau, -80, 0)) : 0;   // weniger Blöcke als top: der Rest zählt nicht
          sum += q[j]; r[b] = -1e30f; wer[j * N + t] = k->blatt[o + b];
        }
        for (long j = 0; j < top; j++) p[j * N + t] = q[j] / sum;
      }
    }
    free(xe);
  });
  free(g); free(ab); free(liste); free(o2); free(tc); free(ta);
}
// Wahl für ganze Sequenzen: text[start[b] + t] ist das Token an Stelle t, ruf (B x T x D) sind die Endzustände oder Paare.
void keim_wahl(long P, long B, long T, const float *ruf, const uint16_t *text, const int64_t *start, const Keim *k) {
  long top = k->top, N = B * T, zu = k->zurueck;
  if (k->wuerfel) {                                        // nur top = 1
    static _Atomic long laufend; long l = atomic_fetch_add(&laufend, 1);
    teile(P, N, ^(long p_, long von, long bis) { for (long t = von; t < bis; t++) {
      uint64_t x = (uint64_t)l << 32 | (uint64_t)t; x += 0x9E3779B97F4A7C15; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9; x = (x ^ x >> 27) * 0x94D049BB133111EB; x ^= x >> 31;
      k->wer[t] = (int32_t)(x % (uint64_t)k->zahl); k->p[t] = 1;
    } });
    return;
  }
  if (!k->tafel) keim_waehle(P, N, ruf, k, k->wer, k->p);
  teile(P, B, ^(long p_, long von, long bis) {
    for (long b = von; b < bis; b++) for (long j = 0; j < top; j++) {
      int32_t *w = k->wer + j * N + b * T; float *p = k->p + j * N + b * T;
      if (k->tafel) for (long t = 0; t < T; t++) { long r = text[start[b] + t] * top + j; w[t] = k->tafel[r]; p[t] = k->tafel_p[r]; }
      if (zu) { int32_t e = w[0]; float q = p[0]; memmove(w + zu, w, (T - zu) * 4); memmove(p + zu, p, (T - zu) * 4); for (long t = 0; t < zu; t++) { w[t] = e; p[t] = q; } }
      if (k->null) for (long t = 0; t < k->ein && t < T; t++) p[t] = 0;
    }
  });
}
#define STELLE(i) ((i) - ((i) % T < ein ? (i) % T : ein))     // Zustand, mit dem Token i rechnet: `ein` Stellen davor, aber nicht vor dem Anfang seiner Sequenz (Länge T)
void keim_halb(long P, long von, long zahl, const float *w, f16 *h) {   // Matrizen von .. von + zahl - 1 nach h: gedreht, mal HW
  teile(P, zahl, ^(long p, long a, long b) {
    PLATZ16(t, DD);
    for (long e = von + a; e < von + b; e++) { h_runter(DD, w + e * DD, HW, t); h_dreh(D, D, t, D, h + e * DD, D); }
    free(t);
  });
}
// liste: Nummern der Besuche, nach Block sortiert. Besuch j = i-ter Block * N + Token.
void keim_vor(long P, long E, long T, long ein, long N, const float *n, const f16 *h, const int32_t *ab, const int32_t *liste, const float *p, float *y) {
  // Zwei Blöcke desselben Tokens dürfen nicht gleichzeitig in dieselbe Zeile schreiben: erst rechnen, dann nach Tokens addieren
  long M = ab[E], top = M / N;
  static f16 *aus; static long hat; if (top > 1 && hat < M) { free(aus); aus = malloc(M * D * 2); hat = M; }
  f16 *au = aus;
  _Atomic long z0 = 0, *hole = &z0; long schritt = E / 400 + 1;
  teile(P, P, ^(long p_, long v_, long b_) {
    PLATZ16(xe, 3 * ST * D); f16 *xt = xe + ST * D, *ye = xt + ST * D;
    for (long a; (a = atomic_fetch_add(hole, schritt)) < E;) for (long e = a; e < a + schritt && e < E; e++) for (long von = ab[e]; von < ab[e + 1]; von += ST) {
      long k = ab[e + 1] - von < ST ? ab[e + 1] - von : ST, kv = RUND32(k);   // in Schritten von 32 Tokens
      for (long j = 0; j < k; j++) {
        long i = liste[von + j];
        if (von + j + VORAUS < ab[E]) { long q = liste[von + j + VORAUS] % N; hol(n + STELLE(q) * D); if (top == 1) hol(y + q * D); }
        h_runter(D, n + STELLE(i % N) * D, p[i] * HN, xe + j * D);
      }
      memset(xe + k * D, 0, (kv - k) * D * 2);
      h_dreh(kv, D, xe, D, xt, ST);
      amx_an(); hmal(kv, D, D, xt, ST, h + e * DD, D, ye, D); amx_aus();
      for (long j = 0; j < k; j++) { long i = liste[von + j]; if (top > 1) memcpy(au + i * D, ye + j * D, D * 2); else h_dazu(D, ye + j * D, 1 / (HW * HN), y + i * D); }
    }
    free(xe);
  });
  if (top > 1) teile(P, (N + 63) / 64, ^(long p_, long von, long bis) { for (long c = von * 64; c < bis * 64 && c < N; c += 64) for (long j = 0; j < top; j++) for (long i = c; i < c + 64 && i < N; i++) h_dazu(D, au + (j * N + i) * D, 1 / (HW * HN), y + i * D); });
}
// Zum Antworten: Tokens t0 .. t0 + N - 1 eines laufenden Textes, y += Summe p W_e n. ruf (wonach gewählt wird), n und text: ab Anfang des Textes, y: nur die neuen Tokens. Gleiche Wahl und gleiche Matrizen wie keim_wahl und keim_vor, aber mit 32 Bit
// gerechnet und ohne alle Blöcke durchzugehen. Je Token wird nur gelesen, was er braucht: grobe Zentren, Zentren seiner Gruppe und top Matrizen.
static void spalten(long m, const float *restrict x, const f16 *restrict a, float f, float *restrict y) {   // y[j] += f * Summe über d von x[d] a[d][j]
  for (long d = 0; d < D; d++) { float q = f * x[d]; const f16 *z = a + d * m; for (long j = 0; j < m; j++) y[j] += q * z[j]; }
}
void keim_weiter(long t0, long N, const Keim *k, const float *ruf, const float *n, const uint16_t *text, float *y) {
  long top = k->top, gr = RUND32(k->E1); int32_t w[top]; float p[top];
  for (long c = 0; c < k->E1; c++) { long m = RUND32(k->ab[c + 1] - k->ab[c]); gr = m > gr ? m : gr; }
  for (long t = t0; t < t0 + N; t++) {
    if (k->null && t < k->ein) continue;
    long q = t > k->zurueck ? t - k->zurueck : 0, s = t > k->ein ? t - k->ein : 0;          // am Anfang des Textes gilt die erste Stelle
    if (k->tafel) for (long j = 0; j < top; j++) { w[j] = k->tafel[text[q] * top + j]; p[j] = k->tafel_p[text[q] * top + j]; }
    else {
      float *e = arbeit(gr), erst = 0, sum = 0; const f16 *z = k->z2;
      memset(e, 0, RUND32(k->E1) * 4); memcpy(e, k->v1, k->E1 * 4);
      spalten(RUND32(k->E1), ruf + q * D, k->z1, 1, e);
      long g = bester(e, k->E1), o = k->ab[g], m = k->ab[g + 1] - o;
      for (long c = 0; c < g; c++) z += D * RUND32(k->ab[c + 1] - k->ab[c]);
      memset(e, 0, RUND32(m) * 4); memcpy(e, k->v2 + o, m * 4);
      spalten(RUND32(m), ruf + q * D, z, 1, e);
      for (long j = 0; j < top; j++) {
        if (j >= m) { w[j] = k->blatt[o]; p[j] = 0; continue; }
        long b = bester(e, m);
        if (!j) erst = e[b];
        sum += p[j] = exp_s(clampf((e[b] - erst) / k->tau, -80, 0)); w[j] = k->blatt[o + b]; e[b] = -1e30f;
      }
      for (long j = 0; j < top; j++) p[j] /= sum;
    }
    for (long j = 0; j < top; j++) if (p[j] > 0) spalten(D, n + s * D, k->h + w[j] * DD, p[j] / HW, y + (t - t0) * D);
  }
}
// Summen je Block. A und F brauchen weniger Text als C: sie nehmen nur das erste 1/teil der Tokens jedes Stapels und zählen es teil-fach. na, nr: so viele Tokens (Summe der Gewichte) stehen für A und F, für C.
// Besuch im Korb: Stapel * top * N + i-ter Block * N + Token. Ein Besuch mit Gewicht p rechnet mit p n, seine Summen zählen p-fach: C = Summe p g n', A = Summe p n n', F = Summe p g g'.
// Die Zustände eines Blocks sind oft fast gleich (zum Beispiel alle nach demselben Token). In halber Genauigkeit stünde in A dann nur ihre gemeinsame Mitte, der Rest wäre Rundungsfehler.
// Deshalb läuft die Matrix-Einheit über die Abweichung d von der Mitte m, die Mitte kommt genau dazu: n n' = d d' + d m' + m d' + m m' und g n' = g d' + g m'
void keim_sammle(long P, long E, long T, long ein, long N, long top, long teil, const float *n, const float *g, const int32_t *ab, const int32_t *liste, const float *p, float *A, float *C, float *F, double *na, double *nr) {
  long M = ab[E] / top; double gr = 0; for (long i = 0; i < M; i += M / 1000 + 1) gr += dot(g + i * D, g + i * D, D) / D;
  float hg = HN / (float)(sqrt(gr / ((M - 1) / (M / 1000 + 1) + 1)) + 1e-30);              // g auf mittlere Größe HN bringen
  _Atomic long z0 = 0, *hole = &z0; long schritt = E / 400 + 1;
  teile(P, P, ^(long p_, long v_, long b_) {
    PLATZ16(xe, 2 * ST * D + 3 * DD); f16 *ge = xe + ST * D, *c = ge + ST * D, *a_ = c + DD, *f = a_ + DD;
    float *xf = malloc((ST + 4) * D * 4), *mi = xf + ST * D, *sg = mi + D, *sd = sg + D, *r = sd + D, q[ST]; long *wo = malloc(ST * sizeof(long));
    for (long a; (a = atomic_fetch_add(hole, schritt)) < E;) for (long e = a; e < a + schritt && e < E; e++) for (long von = ab[e]; von < ab[e + 1]; von += ST) {
      long k = ab[e + 1] - von < ST ? ab[e + 1] - von : ST, v = 0, h = k; float s = 0, sv = 0;
      memset(mi, 0, 3 * D * 4);
      for (long j = 0; j < k; j++) {                                                 // vorne die Tokens, die auch für A und F zählen
        long b = liste[von + j], t = b % N, i = b / (top * N) * N + t, z;
        if (von + j + VORAUS < ab[E]) { long u = liste[von + j + VORAUS], o = u / (top * N) * N + u % N; hol(n + STELLE(o) * D); hol(g + o * D); }
        s += p[b]; if (t * teil < N) { z = v++; sv += p[b]; } else z = --h;
        q[z] = p[b]; wo[z] = i;
        const float *restrict x = n + STELLE(i) * D; float *restrict xz = xf + z * D, pb = p[b];
        for (int d = 0; d < D; d++) { xz[d] = x[d]; mi[d] += pb * x[d]; }
      }
      if (s <= 0) continue;
      for (int d = 0; d < D; d++) mi[d] /= s;
      for (long z = 0; z < k; z++) {
        float w = sqrtf(q[z]), pz = q[z], *restrict xz = xf + z * D; const float *restrict gi = g + wo[z] * D;
        for (int d = 0; d < D; d++) { xz[d] -= mi[d]; sg[d] += pz * gi[d]; }
        if (z < v) for (int d = 0; d < D; d++) sd[d] += pz * xz[d];
        h_runter(D, xz, w * HN, xe + z * D); h_runter(D, gi, w * hg, ge + z * D);
      }
      amx_an();
      hmal(D, D, k, ge, D, xe, D, c, D);
      if (v) { hmal(D, D, v, xe, D, xe, D, a_, D); hmal(D, D, v, ge, D, ge, D, f, D); }
      amx_aus();
      for (int z = 0; z < D; z++) { float *restrict y = C + e * DD + z * D, w = sg[z]; h_dazu(D, c + z * D, 1 / (HN * hg), y); for (int d = 0; d < D; d++) y[d] += w * mi[d]; }
      nr[e] += s;
      if (!v) continue;
      for (int d = 0; d < D; d++) r[d] = teil * (sd[d] + sv * mi[d]);
      for (int z = 0; z < D; z++) { float *restrict y = A + e * DD + z * D, w = mi[z], u = teil * sd[z]; h_dazu(D, a_ + z * D, teil / (HN * HN), y); for (int d = 0; d < D; d++) y[d] += w * r[d] + u * mi[d]; }
      h_dazu(DD, f, teil / (hg * hg), F + e * DD); na[e] += teil * sv;
    }
    free(xe); free(xf); free(wo);
  });
}
static int loese_spd(float *m, float *b) {                   // b = m^-1 b, b liegt spaltenweise (D Spalten)
  __LAPACK_int nn = D, info = 0;
  spotrf_("U", &nn, m, &nn, &info);
  if (!info) spotrs_("U", &nn, &nn, m, &nn, b, &nn, &info);
  return (int)info;
}
static void dreh(const float *restrict a, float *restrict b) { for (int z = 0; z < D; z += 16) for (int s = 0; s < D; s += 16) for (int i = z; i < z + 16; i++) for (int j = s; j < s + 16; j++) b[j * D + i] = a[i * D + j]; }
// Änderung eines Knotens:  kleinster Wert von <X, C> + 1/2 Spur(H X A X') + k/2 Spur(H (X - Xo) Mo (X - Xo)'),  also  X (A + k Mo) = -H^-1 C + k Xo Mo
// H = (F + kn Fo) / (na + kn) + d * mittlere Diagonale. Mo, Fo: Mittel der Mutter (Summen Ao, Fso durch no), Xo: deren Änderung. m: Platz 4 * DD. Rückgabe ungleich 0: gescheitert, X = Xo
static int knoten(const float *a, const float *c, const float *f, double na, const float *xo, const float *ao, const float *fo, double no, double k, double kn, double d, float *x, float *m) {
  float *r = m + DD, *t = r + DD, *q = t + DD, s = 0, u = 1 / (float)(na + kn), kf = (float)(kn / no) * u, ka = (float)(k / no);
  memcpy(x, xo, DD * 4);
  if (na <= 0) return 0;
  for (long i = 0; i < DD; i++) m[i] = f[i] * u + kf * fo[i];
  for (int i = 0; i < D; i++) s += m[i * D + i];
  for (int i = 0; i < D; i++) m[i * D + i] += (float)d * s / D;
  for (long i = 0; i < DD; i++) q[i] = -c[i];
  dreh(q, t);                                             // Spalten von C hintereinander: H liest jede als eine rechte Seite
  if (loese_spd(m, t)) return 1;
  dreh(t, r);                                             // r = -H^-1 C
  MAL(NT, NT, D, D, D, ka, xo, D, ao, D, 1, r, D);
  s = 0;
  for (int i = 0; i < D; i++) s += a[i * D + i] + ka * ao[i * D + i];
  for (float j = DIAG; j < 1; j *= 10) {                  // A ist in den schwächsten Richtungen nur Rundungsfehler, deshalb etwas Diagonale dazu. Reicht sie nicht, mehr davon
    for (long i = 0; i < DD; i++) m[i] = a[i] + ka * ao[i];
    for (int i = 0; i < D; i++) m[i * D + i] += j * s / D;
    memcpy(t, r, DD * 4);
    if (loese_spd(m, t)) continue;                        // jede Zeile von t ist eine rechte Seite
    memcpy(x, t, DD * 4);
    return 0;
  }
  return 1;
}
// Prüfung auf frischem Text: u = W - Wo ist das, was ein Knoten anders macht als seine Mutter. lin = <u, C>, quad = Spur(F u A u') / na^2 * nr (Krümmung aus den eigenen Summen). C ist mit den Blöcken gemessen,
// also verliert, wer u wegnimmt, quad / 2 - lin.
static void probe(const float *w, const float *wo, const float *a, const float *c, const float *f, double na, double nr, double *lin, double *quad, float *m) {
  float *t = m + DD, *q = t + DD;
  *lin = *quad = 0;
  if (na <= 0 || nr <= 0) return;
  for (long i = 0; i < DD; i++) m[i] = w[i] - wo[i];
  MAL(NT, NT, D, D, D, 1, f, D, m, D, 0, t, D);
  MAL(NT, NT, D, D, D, 1, t, D, a, D, 0, q, D);
  double l = 0, k = 0;
  for (int z = 0; z < D; z++) { l += dot(m + z * D, c + z * D, D); k += dot(m + z * D, q + z * D, D); }
  *lin = l; *quad = k / na / na * nr;
}
// Stammbaum: Blöcke sind die Blätter 0 .. E - 1 (E: Platz, leere haben na = 0 und keine Mutter), darüber K innere Knoten (Nummer E + i, i = 0 ist die Wurzel). Tiefe t: innere Knoten folge[tab[t]] .. folge[tab[t + 1] - 1].
// kinder[kab[i]] .. kinder[kab[i + 1] - 1]: Kinder des inneren Knotens i. Jeder Knoten wird zu seiner Mutter hingezogen, so stark wie k[Knoten] gedachte Tokens.
// alt[i]: Tokens, an die sich der innere Knoten noch aus der Zeit erinnert, als er selbst ein Block war. Sie sehen aus wie die seiner Kinder.
typedef struct { long E, K, T; const int32_t *tab, *folge, *kab, *kinder; float *w, *A, *C, *F, *innen; double *na, *nr; const double *alt; } Stamm;   // w, na, nr: E + K Einträge, hinten die inneren Knoten
// A, C, F haben nur Plätze für die Blöcke. Die Summen der inneren Knoten entstehen in jeder Runde neu, sie stehen in innen (K mal A, dann C, dann F). Diesen Platz benutzen alle Bäume nacheinander.
#define SA(x) ((x) < s->E ? s->A + (x) * DD : s->innen + ((x) - s->E) * DD)
#define SC(x) ((x) < s->E ? s->C + (x) * DD : s->innen + (s->K + (x) - s->E) * DD)
#define SF(x) ((x) < s->E ? s->F + (x) * DD : s->innen + (2 * s->K + (x) - s->E) * DD)
void keim_summen(long P, const Stamm *s) {
  for (long t = s->T - 1; t >= 0; t--) {
    _Atomic long z0 = s->tab[t], *hole = &z0;
    teile(P, P, ^(long p, long v_, long b_) {
      for (long q; (q = atomic_fetch_add(hole, 1)) < s->tab[t + 1];) {
        long i = s->folge[q], e = s->E + i; s->na[e] = s->nr[e] = 0;
        float *restrict a = SA(e), *restrict c = SC(e), *restrict f = SF(e);
        memset(a, 0, DD * 4); memset(c, 0, DD * 4); memset(f, 0, DD * 4);
        for (long j = s->kab[i]; j < s->kab[i + 1]; j++) {
          long x = s->kinder[j]; const float *ax = SA(x), *cx = SC(x), *fx = SF(x);
          s->na[e] += s->na[x]; s->nr[e] += s->nr[x];
          for (long l = 0; l < DD; l++) a[l] += ax[l];
          for (long l = 0; l < DD; l++) c[l] += cx[l];
          for (long l = 0; l < DD; l++) f[l] += fx[l];
        }
        if (s->alt[i] > 0 && s->na[e] > 0) {
          float q = (float)(1 + s->alt[i] / s->na[e]); s->na[e] += s->alt[i];
          for (long l = 0; l < DD; l++) { a[l] *= q; f[l] *= q; }
        }
      }
    });
  }
}
void keim_pruefe(long P, const Stamm *s, double *lin, double *quad) {
  _Atomic long z0 = 0, *hole = &z0;
  teile(P, P, ^(long p, long v_, long b_) {
    float *m = arbeit(3 * DD);
    for (long i; (i = atomic_fetch_add(hole, 1)) < s->K;) for (long j = s->kab[i]; j < s->kab[i + 1]; j++) {
      long x = s->kinder[j], e = s->E + i;
      probe(s->w + x * DD, s->w + e * DD, SA(x), SC(x), SF(x), s->na[x], s->nr[x], lin + x, quad + x, m);
    }
  });
}
// Rechnet von der Wurzel zu den Blöcken alle Änderungen aus und wendet sie an (mal kraft). dw: Platz für K Änderungen.
// streck[x] (oder NULL): zusätzlich wird die Eigenart des Knotens x gegenüber seiner Mutter um diesen Teil verlängert (-1 = ganz weg), gemessen an den Matrizen vor der Runde.
long keim_loese(long P, const Stamm *s, const double *k, double kn, double d, double kraft, const float *streck, float *dw) {
  _Atomic long z1 = 0, *kaputt = &z1;
  float *null = calloc(DD, 4), *e0 = malloc(DD * 4 * 4);
  long W0 = s->E;                                          // Wurzel: zieht zu "ändert nichts"
  atomic_fetch_add(kaputt, knoten(SA(W0), SC(W0), SF(W0), s->na[W0], null, SA(W0), SF(W0), s->na[W0] > 0 ? s->na[W0] : 1, k[W0], kn, d, dw, e0));
  free(null); free(e0);
  for (long t = 0; t < s->T; t++) {                        // erst alle Kinder der Tiefe t, dann deren Mutter selbst anwenden
    _Atomic long z0 = s->tab[t], *hole = &z0; long schritt = (s->tab[t + 1] - s->tab[t]) / 400 + 1;
    teile(P, P, ^(long p, long v_, long b_) {
      float *m = malloc(5 * DD * 4), *xb = m + 4 * DD;
      for (long a; (a = atomic_fetch_add(hole, schritt)) < s->tab[t + 1];) for (long q = a; q < a + schritt && q < s->tab[t + 1]; q++) {
        long i = s->folge[q], e = s->E + i; float *we = s->w + e * DD;
        for (long j = s->kab[i]; j < s->kab[i + 1]; j++) {
          long c = s->kinder[j]; float *x = c < s->E ? xb : dw + (c - s->E) * DD, *restrict wc = s->w + c * DD, b = streck ? streck[c] : 0;
          if (knoten(SA(c), SC(c), SF(c), s->na[c], dw + i * DD, SA(e), SF(e), s->na[e] > 0 ? s->na[e] : 1, k[c], kn, d, x, m)) atomic_fetch_add(kaputt, 1);
          if (b) for (long l = 0; l < DD; l++) x[l] += b / (float)kraft * (wc[l] - we[l]);
          if (c < s->E) for (long l = 0; l < DD; l++) wc[l] += (float)kraft * x[l];
        }
      }
      free(m);
    });
  }
  teile(P, s->K, ^(long p, long von, long bis) { for (long l = von * DD; l < bis * DD; l++) s->w[s->E * DD + l] += (float)kraft * dw[l]; });
  return z1;
}
// Teilen: zwei neue Zentren für jeden Block aus wen, aus höchstens HM seiner Tokens im Korb. Erst entlang der größten Streuung, dann drei Schritte k-means mit zwei Gruppen.
// Token i hat die Wahlgröße quelle[zeile[i]], gemessen wird mit dem Maß Q (x = Q n). zentren: m x 2 x D im Raum von x, anteil: Anteil der zweiten Gruppe (0: lässt sich nicht teilen)
#define HM 1024
void keim_teile(long P, long m, const int32_t *wen, const int32_t *ab, const int32_t *liste, const float *quelle, const int32_t *zeile, const float *Q, float *zentren, float *anteil) {
  _Atomic long z0 = 0, *hole = &z0;
  teile(P, P, ^(long p, long v_, long b_) {
    float *q = malloc((2 * HM * D + HM + 2 * D) * 4), *x = q + HM * D, *s = x + HM * D, *v = s + HM, *mi = v + D;
    for (long j; (j = atomic_fetch_add(hole, 1)) < m;) {
      long e = wen[j], k = ab[e + 1] - ab[e], n = k < HM ? k : HM; float *za = zentren + 2 * j * D, *zb = za + D;
      anteil[j] = 0; memset(za, 0, 2 * D * 4);
      if (n < 8) continue;
      for (long i = 0; i < n; i++) memcpy(q + i * D, quelle + (long)zeile[liste[ab[e] + i * k / n]] * D, D * 4);
      MAL(NT, TR, n, D, D, 1, q, D, Q, D, 0, x, D);
      memset(mi, 0, D * 4); for (long i = 0; i < n; i++) for (int d = 0; d < D; d++) mi[d] += x[i * D + d] / n;
      float l = 0, g = 0; for (long i = 0; i < n; i++) for (int d = 0; d < D; d++) { x[i * D + d] -= mi[d]; g += x[i * D + d] * x[i * D + d]; }
      if (g / n < 1e-4f) continue;                         // lauter gleiche Zeilen, zum Beispiel ein Block nur für ein Token
      for (int d = 0; d < D; d++) v[d] = x[(n / 2) * D + d] + 1e-3f * (float)((d * 37 + j) % 17 - 8);
      for (int r = 0; r < 15; r++) {
        cblas_sgemv(CblasRowMajor, NT, n, D, 1, x, D, v, 1, 0, s, 1); cblas_sgemv(CblasRowMajor, TR, n, D, 1, x, D, s, 1, 0, v, 1);
        l = 1 / (sqrtf(dot(v, v, D)) + 1e-20f); for (int d = 0; d < D; d++) v[d] *= l;
      }
      cblas_sgemv(CblasRowMajor, NT, n, D, 1, x, D, v, 1, 0, s, 1);
      long nb = 0;
      for (int r = 0; r < 4; r++) {
        memset(za, 0, 2 * D * 4); nb = 0;
        for (long i = 0; i < n; i++) { int b = s[i] > 0; nb += b; float *restrict c = b ? zb : za; for (int d = 0; d < D; d++) c[d] += x[i * D + d]; }
        if (!nb || nb == n) break;
        for (int d = 0; d < D; d++) { za[d] /= n - nb; zb[d] /= nb; v[d] = zb[d] - za[d]; }
        float o = 0.5f * (dot(zb, zb, D) - dot(za, za, D));
        if (r < 3) { cblas_sgemv(CblasRowMajor, NT, n, D, 1, x, D, v, 1, 0, s, 1); for (long i = 0; i < n; i++) s[i] -= o; }
      }
      for (int d = 0; d < D; d++) { za[d] += mi[d]; zb[d] += mi[d]; }
      anteil[j] = nb && nb < n ? (float)nb / n : 0;
    }
    free(q);
  });
}
