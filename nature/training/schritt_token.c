// TRAINING mit ganzen Tokens: ein kompletter Schritt in C. Schichten wie in schritt.c, dazu zwei große Tabellen:
//   ein (Rang x D): der gelernte Vektor jedes Tokens. w2, b2: Stufe 2 der Ausgabe (netz/ausgabe_token.c).
// In den Tabellen ändern sich nur die Zeilen, die im Schritt vorkamen. Ihre Ableitungen werden erst nach allen Sequenzen je Zeile gesammelt.
#include <Accelerate/Accelerate.h>
#include <stdatomic.h>
#include <time.h>
#include "../cgemeinsam.h"
#include "../netz/geloest.h"
#include "../netz/keim.h"
#include "../netz/reaktor.h"
#define S AUS_S
#define GR AUS_GR
#define U AUS_U
#define W (U ? S / (U ? U : 1) : 1)
#define E (U ? U + W : S)          // Fehler je seltenem Token, wie in netz/ausgabe_token.c
#define EINH (U ? GR * U : GR)     // Gruppen oder Untergruppen, nach denen sortiert wird
long att_groesse(void); long netz_groesse(void); long netz_breite(void); long aust_groesse(void); long aust_raenge(void); long att_platz(long);
void att_vor(long, long, long, const float *, const float *, const float *, float *, float *);
void att_rueck(long, long, long, const float *, const float *, float *, const float *, float *, float *);
void netz_vor(long, long, long, const float *, const float *, float *, float *, float *, float *);
void netz_rueck(long, long, long, const float *, const float *, const float *, const float *, const float *, float *, float *);
long aust_platz(long); long kop_groesse(void);
void fol_zeilen(long, long, long, long, const uint16_t *, int32_t *); void fol_vor(long, long, long, const int32_t *, const float *, float *);
void fol_lerne(long, long, long, long, long, const int32_t *, const float *, float *, float *, float);
void aust_vor(long, const float *, const uint16_t *, const float *, const float *, const float *, float *, float *, int32_t *, int32_t *, float *, float *);
void aust_rueck(long, const uint16_t *, const float *, const float *, const float *, float *, float *, float *, float *);
int aust_fest_geht(void); long aust_fest_zahlen(void); void aust_bereit(long, const float *, const float *, __fp16 *);
void aust_fest(long, const float *, const uint16_t *, const float *, const float *, const __fp16 *, float *, float *); long fest_bytes(void); void fest_packe(const float *, void *); void fest_vor(long, const float *, const void *, float *);
float kop_schritt(long, const float *, const uint16_t *, const uint16_t *, const float *, const float *, float *, float *, const float *, float *);

long tok_groesse(long L) { return L * (att_groesse() + netz_groesse()) + aust_groesse() + kop_groesse(); }   // dichte Parameter: Schichten, Stufe 1, Kopierblick
// Muon: die Änderung einer Matrix wird so gedreht, dass alle Richtungen gleich stark lernen (Newton-Schulz, 5 Runden).
long att_matrix(int, long *); long netz_matrix(int, long *);
typedef struct { long ab, zeilen; } Matrix;
static Matrix mat[256]; static long nMat, nRest, rest[512][2];   // rest: Stücke, die nicht in einer Matrix liegen. Die lernen mit Adam
static void verzeichne(long L) {
  long nA = att_groesse(), nN = netz_groesse(), z, o, ende = tok_groesse(L), a = 0;
  nMat = nRest = 0;
  for (long l = 0; l < L; l++) {
    for (int i = 0; (o = att_matrix(i, &z)) >= 0; i++) mat[nMat++] = (Matrix){ l * (nA + nN) + o, z };
    for (int i = 0; (o = netz_matrix(i, &z)) >= 0; i++) mat[nMat++] = (Matrix){ l * (nA + nN) + nA + o, z };
  }
  for (long i = 0; i <= nMat; i++) {                        // mat ist nach Anfang sortiert
    long e = i < nMat ? mat[i].ab : ende;
    for (; a < e; a += 4096) { rest[nRest][0] = a; rest[nRest++][1] = a + 4096 < e ? a + 4096 : e; }
    if (i < nMat) a = e + mat[i].zeilen * D;
  }
}
static void muon(long z, float *restrict p, float *restrict m, const float *restrict g, float lr) {
  long n = z * D, k = z < D ? z : D;                        // gerechnet wird auf der kürzeren Seite
  float *buf = arbeit(2 * n + 2 * k * k), *x = buf, *y = buf + n, *a = y + n, *b = a + k * k;
  for (long i = 0; i < n; i++) { m[i] = 0.95f * m[i] + g[i]; x[i] = g[i] + 0.95f * m[i]; }
  float s = 1.0f / (sqrtf(dot(x, x, n)) + 1e-12f);
  for (long i = 0; i < n; i++) x[i] *= s;
  for (int r = 0; r < 5; r++) {                             // x = 3,4445 x - 4,775 (xx')x + 2,0315 (xx')(xx')x
    cblas_sgemm(CblasRowMajor, z < D ? CblasNoTrans : CblasTrans, z < D ? CblasTrans : CblasNoTrans, k, k, z < D ? D : z, 1, x, D, x, D, 0, a, k);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, k, k, 2.0315f, a, k, a, k, 0, b, k);
    for (long i = 0; i < k * k; i++) b[i] -= 4.775f * a[i];
    for (long i = 0; i < k; i++) b[i * k + i] += 3.4445f;
    if (z < D) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, z, D, z, 1, b, z, x, D, 0, y, D);
    else cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, z, D, D, 1, x, D, b, D, 0, y, D);
    float *t = x; x = y; y = t;
  }
  for (long i = 0; i < n; i++) p[i] -= lr * x[i];
}

typedef struct { float *att, *n2, *s2, *h; } Schicht;
typedef struct { Schicht *l; float *x[2], *g, *aus, *lp; } Platz;
static Schicht *reihe; static float *bx, *bg, *bn, *bs, *bh; static int32_t *bwer, *bliste, *bab; static long hatR, hatE;   // Blockschicht: was vom Vorwärtsweg aller Sequenzen aufgehoben wird
static Platz *plaetze; static long hatP, hatT, hatL, hatB;
// Stoppuhren (nur mit -DMESSEN, siehe training/profil_token.py): Sekunden aller Kerne je Abschnitt
enum { U_EIN, U_FOLV, U_ATTV, U_NETZV, U_AUSV, U_KOP, U_AUSR, U_NETZR, U_ATTR, U_GEIN, U_SORT, U_SUMME, U_MUON, U_ADAM, U_FOLL, U_EINL, U_W2, U_BWAHL, U_BVOR, U_BRUECK, U_WAND1, U_WAND2, U_ZAHL };
double uhr[U_ZAHL];
#include <time.h>
double sam_uhr[6];   // ausgerechnete Blöcke: Wandzeit von Kern, Wahl, Anwenden (Brutreaktor: steht bei der Wahl), Ausgabe, Sammeln oder Einlagern (Sekunden, werden aufaddiert)
static double wanduhr(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }
#define WAND(i) do { double j_ = wanduhr(); sam_uhr[i] += j_ - w0; w0 = j_; } while (0)
#ifdef MESSEN
#include <time.h>
static inline double zeit(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }
#define AB(v) double v = zeit()
#define BIS(v, k) do { double j = zeit(); u_[k] += j - v; v = j; } while (0)
#define SAMMLE static pthread_mutex_t mx = PTHREAD_MUTEX_INITIALIZER; pthread_mutex_lock(&mx); for (int i = 0; i < U_WAND1; i++) uhr[i] += u_[i]; pthread_mutex_unlock(&mx)
#include <pthread.h>
#else
#define AB(v)
#define BIS(v, k)
#define SAMMLE
#endif
#define FOL 8   // höchstens so viele Tabellen im kurzen Blick
static float *gein, *fehler, *eingabe; static int32_t *anzahl, *gruppe, *folge, *anfang, *fz;   // je Sequenz bzw. je Token des Schritts

static void schicht_neu(Schicht *k, long T) { k->att = malloc(att_platz(T) * 4); k->n2 = malloc(T * D * 4); k->s2 = malloc(T * 4); k->h = malloc(T * netz_breite() * 4); }
static void besorge(long P, long B, long T, long L) {
  if (P <= hatP && B <= hatB && T == hatT && L == hatL) return;   // alter Speicher bleibt bei Größenwechsel liegen, passiert nur beim Testen
  hatP = P; hatB = B; hatT = T; hatL = L;
  verzeichne(L);
  plaetze = calloc(P, sizeof(Platz));
  for (long p = 0; p < P; p++) {
    Platz *q = plaetze + p;
    q->l = calloc(L, sizeof(Schicht)); q->g = malloc(tok_groesse(L) * 4);
    for (int i = 0; i < 2; i++) q->x[i] = malloc(T * D * 4);
    q->aus = malloc(aust_platz(T) * 4); q->lp = malloc(3 * T * 4);
    for (long l = 0; l < L; l++) { Schicht *k = q->l + l; schicht_neu(k, T); }
  }
  gein = malloc(B * T * D * 4); fehler = malloc(B * T * E * 4); eingabe = malloc(B * T * D * 4);
  fz = malloc(B * T * FOL * 4); anzahl = malloc(B * 4); gruppe = malloc(B * T * 4); folge = malloc(2 * B * T * 4); anfang = malloc((aust_raenge() + 1 + EINH + 1) * 4);
}

static void besorge_bloecke(long B, long T, long L, long Eb) {   // zwischen vorwärts und rückwärts liegen alle Sequenzen, deshalb braucht jede ihren eigenen Platz
  long N = B * T;
  if (hatR != B * L || hatE != Eb) {
    for (long i = 0; i < hatR; i++) { free(reihe[i].att); free(reihe[i].n2); free(reihe[i].s2); free(reihe[i].h); }
    free(reihe); free(bx); free(bg); free(bn); free(bs); free(bh); free(bwer); free(bliste); free(bab);
    reihe = malloc(B * L * sizeof(Schicht)); for (long i = 0; i < B * L; i++) schicht_neu(reihe + i, T);
    bx = malloc(N * D * 4); bg = malloc(N * D * 4); bn = malloc(N * D * 4); bs = malloc(N * 4); bh = malloc(N * BH * 4); bwer = malloc(N * 4); bliste = malloc(N * 4); bab = malloc((Eb + 1) * 4);
    hatR = B * L; hatE = Eb;
  }
}
static void adam(long n, float *restrict p, float *restrict m, float *restrict v, const float *restrict g, float lr, float c1, float c2) {
  for (long i = 0; i < n; i++) {
    m[i] = 0.9f * m[i] + 0.1f * g[i];
    v[i] = 0.99f * v[i] + 0.01f * g[i] * g[i];
    p[i] -= lr * (m[i] * c1 / sqrtf(v[i] * c2 + 1e-16f));
  }
}

#include "../attention/merkmale.h"
// Keimzentren (netz/keim.c): Blöcke aller Bäume wählen und anwenden. n: normierte Endzustände, y: Ausgang der Blöcke, vorher = n
static void wald_vor(long P, long B, long T, long nK, const Keim *keim, const uint16_t *text, const int64_t *start, const float *n, float *y) {
  static int32_t *kliste, *kab; static float *paar; static long hatN, hatG, hatP;
  long N = B * T, M = N, gr = 0; double w0 = wanduhr(); const float *taf = NULL;
  for (long j = 0; j < nK; j++) { gr = keim[j].zahl > gr ? keim[j].zahl : gr; M = keim[j].top * N > M ? keim[j].top * N : M; if (keim[j].taf) taf = keim[j].taf; }
  if (hatN < M) { free(kliste); kliste = malloc(M * 4); hatN = M; }
  if (hatG < gr) { free(kab); kab = malloc((gr + 1) * 4); hatG = gr; }
  if (taf && hatP < N) { free(paar); paar = malloc(N * D * 4); hatP = N; }
  float *pa = paar;
  if (taf) teile(P, B, ^(long p_, long von, long bis) { for (long b = von; b < bis; b++) mer_rechne(M_PAAR, T, text + start[b], taf, NULL, pa + b * T * D); });   // alle Bäume benutzen dieselben Vektoren
  for (long j = 0; j < nK; j++) {
    keim_wahl(P, B, T, keim[j].taf ? pa : n, text, start, keim + j); blk_sortiere(N * keim[j].top, keim[j].wer, keim[j].zahl, kab, kliste); WAND(1);
    keim_vor(P, keim[j].zahl, T, keim[j].ein, N, n, keim[j].h, kab, kliste, keim[j].p, y); WAND(2);
  }
}
typedef struct { long zahl; Rea *r[8]; long ruf[8], ein[8]; const float *tafel; float *merk[9]; } Brut;   // mehrere Bäume ausgerechneter Blöcke (modell.py): welches Merkmal (attention/merkmale.c) wählt und mit welchem gerechnet wird, merk[0] bleibt leer (Endzustand)
typedef struct { float *ein, *ein_m, *ein_v, *w2, *w2_m, *w2_v, *b2, *b2_m, *b2_v, *fol, *fol_v; } Tab;   // fol: kurzer Blick (attention/folgen.c), nF Tabellen mit 2^bitsF Zeilen

// text: Ränge, start[b]: Anfang von Sequenz b. maske (oder NULL): je Token des Textes 1, wenn es als Ziel zählt. So lernt ein Gespräch nur aus den Antworten. Sind g_aus, gein_aus, gw2_aus, gb2_aus gesetzt, werden nur Ableitungen geliefert (für Tests).
float schritt_token(long P, long B, long T, long L, const uint16_t *text, const uint8_t *maske, const int64_t *start, float *p, float *m, float *v, const Tab *tab, const float *decay,
                    float lr, float lr_ein, float lr_aus, float lr_muon, long nr, long nF, long bitsF, float lr_fol, const Blk *bl, float lr_blk, float rate_z, float *g_aus, float *gein_aus, float *gw2_aus, float *gb2_aus, float *gblk_aus, float *sam_n, float *sam_s, float *sam_g, Gel *gel, long nK, const Keim *keim, Brut *brut) {
  besorge(P, B, T, L);
  if (bl || nK) besorge_bloecke(B, T, L, bl ? bl->E1 * bl->E2 : 1);
  long nA = att_groesse(), nN = netz_groesse(), nP = tok_groesse(L), V = aust_raenge();
  long ziele = maske ? 0 : B * T;
  if (maske) for (long b = 0; b < B; b++) for (long t = 1; t <= T; t++) ziele += maske[start[b] + t] != 0;
  float skala = 1.0f / (ziele ? ziele : 1), *verlust = calloc(P, 4);
  _Atomic long z1 = 0, *hole = &z1;
  AB(wand); double u_w[U_ZAHL] = {0}; (void)u_w;
  // Eine Sequenz in drei Abschnitten. Ohne Blockschicht direkt hintereinander, mit ihr rechnet dazwischen die Blockschicht für alle Sequenzen auf einmal.
  void (^vor)(Platz *, Schicht *, long, float *, float *, float **, double *) = ^(Platz *q, Schicht *ls, long b, float *x, float *o, float **ende, double *u_) {
    AB(z_);
    const uint16_t *tx = text + start[b];
    const float *pl = p;
    for (long t = 0; t < T; t++) memcpy(x + t * D, tab->ein + (long)tx[t] * D, D * 4);
    BIS(z_, U_EIN);
    if (nF) { fol_zeilen(0, T, nF, bitsF, tx, fz + b * T * nF); fol_vor(T, nF, bitsF, fz + b * T * nF, tab->fol, x); }
    BIS(z_, U_FOLV);
    for (long l = 0; l < L; l++, pl += nA + nN) {
      Schicht *k = ls + l;
      att_vor(1, 1, T, x, pl, decay, o, k->att); BIS(z_, U_ATTV);
      netz_vor(1, 1, T, o, pl + nA, x, k->n2, k->s2, k->h); BIS(z_, U_NETZV);
    }
    *ende = x;
  };
  float (^ausgabe)(Platz *, long, const float *, float *, double *) = ^float(Platz *q, long b, const float *x, float *o, double *u_) {   // o: Ableitung am Zustand x
    AB(z_);
    const uint16_t *tx = text + start[b];
    const float *pl = p + L * (nA + nN), *pk = pl + aust_groesse();
    float *gew = q->lp + T, *sk = gew + T;
    for (long t = 0; t < T; t++) sk[t] = !maske || maske[start[b] + t + 1] ? skala : 0;
    aust_vor(T, x, tx + 1, pl, tab->w2, tab->b2, q->lp, q->aus, anzahl + b, gruppe + b * T, fehler + b * T * E, eingabe + b * T * D);
    BIS(z_, U_AUSV);
    memset(o, 0, T * D * 4);
    float l = kop_schritt(T, x, tx, tx + 1, pk, q->lp, o, q->g + (pk - p), sk, gew);
    BIS(z_, U_KOP);
    for (long t = 0; t < T; t++) gew[t] *= sk[t];
    aust_rueck(T, tx + 1, pl, tab->w2, gew, q->aus, o, q->g + (pl - p), fehler + b * T * E);
    BIS(z_, U_AUSR);
    return l;
  };
  void (^zurueck)(Platz *, Schicht *, long, float *, float *, double *) = ^(Platz *q, Schicht *ls, long b, float *x, float *o, double *u_) {   // x: Ableitung am Ende der Schichten, o: Platz
    AB(z_);
    const float *pl = p + L * (nA + nN);
    for (long l = L - 1; l >= 0; l--) {
      Schicht *k = ls + l;
      pl -= nA + nN;
      float *gl = q->g + (pl - p);
      netz_rueck(1, 1, T, pl + nA, k->n2, k->s2, k->h, x, o, gl + nA); BIS(z_, U_NETZR);
      att_rueck(1, 1, T, pl, decay, k->att, o, x, gl); BIS(z_, U_ATTR);
    }
    memcpy(gein + b * T * D, x, T * D * 4); BIS(z_, U_GEIN);
  };
  const int lernt = lr > 0 || g_aus;
  if ((nK || brut) && !lernt) {   // Keimzentren (netz/keim.c) oder Brutreaktor (netz/reaktor.c) am eingefrorenen Kern: Kern vorwärts, Blöcke aller Bäume wählen und anwenden, Fehler an ihrem Ausgang messen. Am Kern wird nichts gelernt.
    // Keimzentren: Die Summen bildet netz/keim.py, wenn der Korb voll ist. Brutreaktor: Neue Tokens werden gleich hier eingelagert (ohne Maske).
    // sam_n: Endzustände des Kerns, sam_s: Ausgang der Blöcke (N x D), sam_g: Ableitung des Loss jedes Tokens danach
    _Atomic long y1 = 0, *h1 = &y1;
    double w0 = wanduhr();
    // Der Kern lernt nicht: seine Gewichte einmal je Aufruf in halber Genauigkeit bereitlegen (0,1 ms)
    long je = fest_bytes(), n16 = aust_fest_geht() ? aust_fest_zahlen() : 0; char *fest; if (posix_memalign((void **)&fest, 128, L * je + n16 * 2 + 128)) abort();
    for (long l = 0; l < L; l++) fest_packe(p + l * (nA + nN) + nA, fest + l * je);
    const __fp16 *w16 = n16 ? (__fp16 *)(fest + L * je) : NULL; if (n16) aust_bereit(P, p + L * (nA + nN), tab->w2, (__fp16 *)w16);
    static int32_t *sliste, *sab; static long hatN, hatG;
    long N = B * T, Z = brut ? brut->zahl : 0, Eg = 0;
    for (long j = 0; j < Z; j++) Eg = brut->r[j]->s[2].n > Eg ? brut->r[j]->s[2].n : Eg;
    if (hatN < N * Z) { free(sliste); sliste = malloc(N * Z * 4); hatN = N * Z; }
    if (hatG < (Eg + 1) * Z) { free(sab); sab = malloc((Eg + 1) * Z * 4); hatG = (Eg + 1) * Z; }
    const float *(^merk)(long) = ^const float *(long art) { return art ? brut->merk[art] : sam_n; };
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      Platz *q = plaetze + teil;
      for (long b; (b = atomic_fetch_add(hole, 1)) < B;) {
        float *x, *n = sam_n + b * T * D;
        if (nF) vor(q, q->l, b, q->x[0], q->x[1], &x, u_);
        else {
          x = q->x[0];
          for (long t = 0; t < T; t++) memcpy(x + t * D, tab->ein + (long)text[start[b] + t] * D, D * 4);
          for (long l = 0; l < L; l++) { att_vor(1, 1, T, x, p + l * (nA + nN), decay, q->x[1], q->l[l].att); fest_vor(T, q->x[1], fest + l * je, x); }
        }
        for (long t = 0; t < T; t++) norm_vor(x + t * D, n + t * D);
        memcpy(sam_s + b * T * D, n, T * D * 4);
        if (brut) for (long a = 1; a < mer_arten(); a++) if (brut->merk[a]) mer_rechne(a, T, text + start[b], brut->tafel, n, brut->merk[a] + b * T * D);
      }
    });
    WAND(0);
    if (nK) { wald_vor(P, B, T, nK, keim, text, start, sam_n, sam_s); w0 = wanduhr(); }
    for (long j = 0; j < Z; j++) rea_vor(P, N, merk(brut->ruf[j]), merk(brut->ein[j]), brut->r[j], sab + j * (Eg + 1), sliste + j * N, sam_s);
    if (Z) WAND(1);
    teile(P, P, ^(long teil, long von, long bis) {
      Platz *q = plaetze + teil;
      const float *pl = p + L * (nA + nN), *pk = pl + aust_groesse();
      float *gew = q->lp + T, *sk = gew + T, *f = malloc(T * E * 4); int32_t zahl, *grp = malloc(T * 4);
      for (long b; (b = atomic_fetch_add(h1, 1)) < B;) {
        const uint16_t *tx = text + start[b]; const float *x = sam_s + b * T * D; float *o = sam_g + b * T * D;
        memset(o, 0, T * D * 4);
        for (long t = 0; t < T; t++) sk[t] = !maske || maske[start[b] + t + 1] ? 1 : 0;   // 0: aus diesem Ziel wird nichts gelernt. Eine Ableitung hat die Stelle trotzdem, wenn der Kopierblick später zu ihr zurückschaut
        if (w16) {
          float *n = q->aus, *gn = n + T * D, s[T];
          for (long t = 0; t < T; t++) s[t] = norm_vor(x + t * D, n + t * D);
          aust_fest(T, n, tx + 1, pl, tab->b2, w16, q->lp, gn);
          verlust[teil] += skala * kop_schritt(T, x, tx, tx + 1, pk, q->lp, o, NULL, sk, gew);
          for (long t = 0; t < T; t++) norm_rueck(n + t * D, s[t] * gew[t] * sk[t], gn + t * D, o + t * D);
          continue;
        }
        aust_vor(T, x, tx + 1, pl, tab->w2, tab->b2, q->lp, q->aus, &zahl, grp, f, NULL);
        verlust[teil] += skala * kop_schritt(T, x, tx, tx + 1, pk, q->lp, o, NULL, sk, gew);
        for (long t = 0; t < T; t++) gew[t] *= sk[t];
        aust_rueck(T, tx + 1, pl, tab->w2, gew, q->aus, o, NULL, f);
      }
      free(f); free(grp);
    });
    WAND(3);
    for (long j = 0; j < Z; j++) rea_fuettere(P, merk(brut->ein[j]), sam_g, brut->r[j], sab + j * (Eg + 1), sliste + j * N);
    if (Z) WAND(4);
    float l = 0; for (long i = 0; i < P; i++) l += verlust[i];
    free(verlust); free(fest);
    return l;
  }
  if (sam_n && !nK) {   // nur sammeln (netz/geloest.c): Endzustände n, 1 / ihr Effektivwert und die Ableitung des Loss jedes Tokens nach n. Am Kern wird nichts gelernt. gel: geltende Blöcke anwenden und ihre Summen füllen.
    static float *sx; static int32_t *swer, *sliste, *sab; static long hatN, hatG;
    long N = B * T, Eg = gel ? gel->wahl.E1 * gel->wahl.E2 : 0;
    if (hatN < N) { free(sx); free(swer); free(sliste); sx = malloc(N * D * 4); swer = malloc(N * 4); sliste = malloc(N * 4); hatN = N; }
    if (hatG < Eg) { free(sab); sab = malloc((Eg + 1) * 4); hatG = Eg; }
    _Atomic long y1 = 0, *h1 = &y1;
    double w0 = wanduhr();
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      Platz *q = plaetze + teil;
      memset(q->g, 0, nP * 4);
      for (long b; (b = atomic_fetch_add(hole, 1)) < B;) {
        float *x;
        vor(q, q->l, b, sx + b * T * D, q->x[1], &x, u_);
        for (long t = 0; t < T; t++) sam_s[b * T + t] = norm_vor(x + t * D, sam_n + (b * T + t) * D);
      }
    });
    WAND(0);
    if (gel) { blk_waehle(P, N, sam_n, &gel->wahl, swer); blk_sortiere(N, swer, Eg, sab, sliste); WAND(1); gel_vor(P, Eg, sam_n, sam_s, gel->w, sab, sliste, sx); WAND(2); }
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      Platz *q = plaetze + teil;
      for (long b; (b = atomic_fetch_add(h1, 1)) < B;) {
        float *o = q->x[0];
        verlust[teil] += ausgabe(q, b, sx + b * T * D, o, u_);
        for (long t = 0; t < T; t++) { long i = b * T + t; float f = 1 / (skala * sam_s[i]); for (int d = 0; d < D; d++) sam_g[i * D + d] = f * o[t * D + d]; }
      }
    });
    WAND(3);
    if (gel) gel_sammle(P, Eg, sam_n, sam_g, sab, sliste, gel->A, gel->C, gel->anzahl);
    WAND(4);
    float l = 0; for (long i = 0; i < P; i++) l += verlust[i];
    free(verlust);
    return l;
  }
  if (!bl && !nK) teile(P, P, ^(long teil, long von, long bis) {
    double u_[U_ZAHL] = {0}; (void)u_;
    Platz *q = plaetze + teil;
    memset(q->g, 0, nP * 4);
    for (long b; (b = atomic_fetch_add(hole, 1)) < B;) {
      float *x;
      vor(q, q->l, b, q->x[0], q->x[1], &x, u_);
      float *o = x == q->x[0] ? q->x[1] : q->x[0];
      verlust[teil] += ausgabe(q, b, x, o, u_);
      zurueck(q, q->l, b, o, x, u_);
    }
    SAMMLE;
  });
  else if (nK) {   // Keimzentren am Kern, der selbst weiterlernt. sam_n, sam_s, sam_g wie oben. Für den Kern zählen die Blöcke als feste Verschiebung, die Ableitung geht unverändert an ihnen vorbei
    _Atomic long y1 = 0, y2 = 0, *h1 = &y1, *h2 = &y2; double w0 = wanduhr();
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      Platz *q = plaetze + teil;
      memset(q->g, 0, nP * 4);
      for (long b; (b = atomic_fetch_add(hole, 1)) < B;) {
        float *x, *n = sam_n + b * T * D;
        vor(q, reihe + b * L, b, bx + b * T * D, q->x[1], &x, u_);
        for (long t = 0; t < T; t++) bs[b * T + t] = norm_vor(x + t * D, n + t * D);
        memcpy(sam_s + b * T * D, n, T * D * 4);
      }
    });
    WAND(0);
    wald_vor(P, B, T, nK, keim, text, start, sam_n, sam_s); w0 = wanduhr();
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      for (long b; (b = atomic_fetch_add(h1, 1)) < B;) {
        float *g = sam_g + b * T * D, *gx = bg + b * T * D;
        verlust[teil] += ausgabe(plaetze + teil, b, sam_s + b * T * D, g, u_);
        memset(gx, 0, T * D * 4);
        for (long t = 0; t < T; t++) norm_rueck(sam_n + (b * T + t) * D, bs[b * T + t], g + t * D, gx + t * D);
        for (long i = 0; i < T * D; i++) g[i] /= skala;
      }
    });
    WAND(3);
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      Platz *q = plaetze + teil;
      for (long b; (b = atomic_fetch_add(h2, 1)) < B;) zurueck(q, reihe + b * L, b, bg + b * T * D, q->x[1], u_);
    });
    WAND(0);
  }
  else {
    long NT_ = B * T, Eb = bl->E1 * bl->E2;
    _Atomic long y1 = 0, y2 = 0, *h1 = &y1, *h2 = &y2;
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      Platz *q = plaetze + teil;
      memset(q->g, 0, nP * 4);
      for (long b; (b = atomic_fetch_add(hole, 1)) < B;) {
        float *x;
        vor(q, reihe + b * L, b, bx + b * T * D, q->x[1], &x, u_);
        for (long t = 0; t < T; t++) bs[b * T + t] = norm_vor(x + t * D, bn + (b * T + t) * D);
      }
      SAMMLE;
    });
    AB(w_); double u_[U_ZAHL] = {0}; (void)u_;
    if (nr == 1 && !g_aus) blk_anfang(NT_, bn, bl);
    blk_waehle(P, NT_, bn, bl, bwer); blk_sortiere(NT_, bwer, Eb, bab, bliste); BIS(w_, U_BWAHL);
    blk_vor(P, Eb, bn, bl->w, bab, bliste, bx, bh); BIS(w_, U_BVOR);
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      for (long b; (b = atomic_fetch_add(h1, 1)) < B;) verlust[teil] += ausgabe(plaetze + teil, b, bx + b * T * D, bg + b * T * D, u_);
      SAMMLE;
    });
#ifdef MESSEN
    w_ = zeit();
#endif
    blk_rueck(P, Eb, bn, bs, bl, bab, bliste, bh, bg, lr_blk, gblk_aus);
    if (!g_aus && rate_z > 0) blk_folge(P, bn, bl, bab, bliste, rate_z, 0.003f);
    BIS(w_, U_BRUECK);
#ifdef MESSEN
    for (int i = U_BWAHL; i <= U_BRUECK; i++) uhr[i] += u_[i];
#endif
    teile(P, P, ^(long teil, long von, long bis) {
      double u_[U_ZAHL] = {0}; (void)u_;
      Platz *q = plaetze + teil;
      for (long b; (b = atomic_fetch_add(h2, 1)) < B;) zurueck(q, reihe + b * L, b, bg + b * T * D, q->x[1], u_);
      SAMMLE;
    });
  }
#ifdef MESSEN
  { double j = zeit(); uhr[U_WAND1] += j - wand; wand = j; }
#endif
  // Wer steht wo: Positionen nach Token sortiert (Eingabe) und vermerkte seltene Tokens nach Gruppe (Stufe 2)
  int32_t *ae = anfang, *ag = anfang + V + 1, *fe = folge, *fg = folge + B * T;
  memset(anfang, 0, (V + 1 + EINH + 1) * 4);
  for (long b = 0; b < B; b++) {
    for (long t = 0; t < T; t++) ae[text[start[b] + t] + 1]++;
    for (long k = 0; k < anzahl[b]; k++) ag[gruppe[b * T + k] + 1]++;
  }
  for (long i = 0; i < V; i++) ae[i + 1] += ae[i];
  for (long i = 0; i < EINH; i++) ag[i + 1] += ag[i];
  int32_t *wo = malloc((V + EINH) * 4), *wg = wo + V;
  memcpy(wo, ae, V * 4); memcpy(wg, ag, EINH * 4);
  for (long b = 0; b < B; b++) {
    for (long t = 0; t < T; t++) fe[wo[text[start[b] + t]]++] = (int32_t)(b * T + t);
    for (long k = 0; k < anzahl[b]; k++) fg[wg[gruppe[b * T + k]]++] = (int32_t)(b * T + k);
  }
  free(wo);
#ifdef MESSEN
  { double j = zeit(); uhr[U_SORT] += j - wand; wand = j; }
#endif
  if (g_aus) { memset(gein_aus, 0, V * D * 4); memset(gw2_aus, 0, (long)GR * (S + U) * D * 4); memset(gb2_aus, 0, (long)GR * (S + U) * 4); }
  float c1 = 1.0f / (1 - powf(0.9f, nr)), c2 = 1.0f / (1 - powf(0.99f, nr));
  _Atomic long z2 = 0, z3 = 0, z4 = 0, *hp = &z2, *he = &z3, *hg = &z4, z5 = 0, z6 = 0, *hm = &z5, *hr = &z6, z7 = 0, *fertig = &z7;
  teile(P, P, ^(long teil, long von, long bis) {
    double u_[U_ZAHL] = {0}; (void)u_; AB(z_);
    for (long a; (a = atomic_fetch_add(hp, 4096)) < nP;) {
      long n = a + 4096 > nP ? nP - a : 4096;
      float *restrict g = plaetze[0].g + a;
      for (long z = 1; z < P; z++) { const float *restrict h = plaetze[z].g + a; for (long i = 0; i < n; i++) g[i] += h[i]; }
      if (g_aus) memcpy(g_aus + a, g, n * 4); else if (lr_muon <= 0) adam(n, p + a, m + a, v + a, g, lr, c1, c2);
      atomic_fetch_add(fertig, n);
    }
    BIS(z_, U_SUMME);
    if (!g_aus && lr_muon > 0) {
      while (atomic_load(fertig) < nP) __asm__ volatile("yield");   // eine Matrix braucht die fertige Summe aller Kerne
      const float *g = plaetze[0].g;
      for (long i; (i = atomic_fetch_add(hm, 1)) < nMat;) muon(mat[i].zeilen, p + mat[i].ab, m + mat[i].ab, g + mat[i].ab, lr_muon);
      BIS(z_, U_MUON);
      for (long i; (i = atomic_fetch_add(hr, 1)) < nRest;) { long a = rest[i][0]; adam(rest[i][1] - a, p + a, m + a, v + a, g + a, lr, c1, c2); }
    }
    BIS(z_, U_ADAM);
    if (nF && !g_aus) fol_lerne(teil, P, B * T, nF, bitsF, fz, gein, tab->fol, tab->fol_v, lr_fol);
    BIS(z_, U_FOLL);
    for (long a; (a = atomic_fetch_add(he, 256)) < V;) for (long i = a; i < a + 256 && i < V; i++) if (ae[i + 1] > ae[i]) {
      float g[D] = {0};
      for (long k = ae[i]; k < ae[i + 1]; k++) { const float *restrict h = gein + (long)fe[k] * D; for (int j = 0; j < D; j++) g[j] += h[j]; }
      if (g_aus) memcpy(gein_aus + i * D, g, D * 4); else adam(D, tab->ein + i * D, tab->ein_m + i * D, tab->ein_v + i * D, g, lr_ein, c1, c2);
    }
    BIS(z_, U_EINL);
    if (U) for (long i; (i = atomic_fetch_add(hg, 1)) < GR;) if (ag[(i + 1) * U] > ag[i * U]) {   // drei Stufen: erst die Untergruppen der Gruppe, dann je Untergruppe ihre Tokens
      long a0 = ag[i * U], n = ag[(i + 1) * U] - a0;
      float *e = arbeit(n * (E + D) + (U + W) * (D + 1)), *xe = e + n * E, *g = xe + n * D, *gb = g + (U + W) * D;
      for (long k = 0; k < n; k++) { long w = fg[a0 + k]; memcpy(e + k * E, fehler + w * E, E * 4); memcpy(xe + k * D, eingabe + w * D, D * 4); }
      for (long u = -1; u < U; u++) {
        long von = u < 0 ? 0 : ag[i * U + u] - a0, m = u < 0 ? n : ag[i * U + u + 1] - a0 - von, z = u < 0 ? U : W, r = u < 0 ? (long)GR * S + i * U : i * S + u * W;
        if (!m) continue;
        const float *eu = e + von * E + (u < 0 ? 0 : U);
        memset(gb, 0, z * 4);
        for (long k = 0; k < m; k++) for (long c = 0; c < z; c++) gb[c] += eu[k * E + c];
        if (m > 3) cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, z, D, m, 1, eu, E, xe + von * D, D, 0, g, D);
        else { memset(g, 0, z * D * 4); for (long k = 0; k < m; k++) for (long c = 0; c < z; c++) { float f = eu[k * E + c]; const float *restrict xk = xe + (von + k) * D; float *restrict gc = g + c * D; for (int j = 0; j < D; j++) gc[j] += f * xk[j]; } }
        if (g_aus) { memcpy(gw2_aus + r * D, g, z * D * 4); memcpy(gb2_aus + r, gb, z * 4); continue; }
        adam(z * D, tab->w2 + r * D, tab->w2_m + r * D, tab->w2_v + r * D, g, lr_aus, c1, c2);
        adam(z, tab->b2 + r, tab->b2_m + r, tab->b2_v + r, gb, lr_aus, c1, c2);
      }
    }
    if (!U) for (long i; (i = atomic_fetch_add(hg, 1)) < GR;) if (ag[i + 1] > ag[i]) {
      long n = ag[i + 1] - ag[i];
      float *e = arbeit(n * (S + D) + S * D + S), *xe = e + n * S, *g = xe + n * D, *gb = g + S * D;
      memset(gb, 0, S * 4);
      for (long k = 0; k < n; k++) {
        long w = fg[ag[i] + k];
        memcpy(e + k * S, fehler + w * S, S * 4); memcpy(xe + k * D, eingabe + w * D, D * 4);
        for (int c = 0; c < S; c++) gb[c] += e[k * S + c];
      }
      cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, S, D, n, 1, e, S, xe, D, 0, g, D);
      long r = i * S;
      if (g_aus) { memcpy(gw2_aus + r * D, g, S * D * 4); memcpy(gb2_aus + r, gb, S * 4); continue; }
      adam(S * D, tab->w2 + r * D, tab->w2_m + r * D, tab->w2_v + r * D, g, lr_aus, c1, c2);
      adam(S, tab->b2 + r, tab->b2_m + r, tab->b2_v + r, gb, lr_aus, c1, c2);
    }
    BIS(z_, U_W2); SAMMLE;
  });
#ifdef MESSEN
  uhr[U_WAND2] += zeit() - wand;
#endif
  float l = 0;
  for (long i = 0; i < P; i++) l += verlust[i];
  free(verlust);
  return l;
}
