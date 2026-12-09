// Brutreaktor (netz/reaktor.c) für den Trainingsschritt: ausgerechnete Blöcke, von denen jeder für sich reift.
#pragma once
#include <stdint.h>
typedef struct {               // eine Stufe des Baums: 0 grobe Gruppen, 1 Obergruppen, 2 Blöcke
  long n;                      // so viele Gruppen hat die Stufe
  float *z, *b;                // für die Wahl: gewählt wird die Gruppe mit dem größten z * Merkmal + b
  float *mz, *mb;              // woraus z und b entstehen: Mittelpunkt und Ausgleich (zu volle Gruppen werden unattraktiver)
  __fp16 *zh; float *bh;       // z und b fertig für die Wahl (rea_bereit): je Gruppe darüber D x Kinder, aufgefüllt auf ein Vielfaches von 32
  __fp16 *h;                   // w gedreht in halber Genauigkeit, damit wird gerechnet. Nicht bei groben Gruppen
  float *w, *A, *C, *F;        // je Gruppe D x D: geltende Matrix, Summe n n' und Summe g g' (nur oberes Dreieck), Summe g n' seit der letzten Reife
  int64_t *na, *nc, *nw;       // Tokens in A und F, Tokens in C, alle Tokens bisher. nw > nc heißt: schon einmal gereift
  double *lk, *lin, *quad;     // Probe: gelernter Logarithmus, mit dem k malgenommen wird, dazu das Ergebnis der letzten Probe jeder Gruppe
  double k, kraft, erste, wachs;   // gedachte Tokens, die für die Gruppe darüber sprechen, Schrittweite, reif nach mindestens so vielen neuen Tokens und wenn wachs-mal so viele neue da sind wie bei der letzten Reife
  double mv, mk;              // Mittel der ganzen Stufe aus der letzten Probe: beste Verlängerung und lk. Danach richtet sich, wer selbst noch wenig Text hatte
} Stufe;
typedef struct {
  long f[3];                   // Verzweigung: f[0] grobe Gruppen, je f[1] Obergruppen, je f[2] Blöcke. f[1] = 1: grobe Gruppe und Obergruppe sind dasselbe
  Stufe s[3];
  long cap; __fp16 *puf; int32_t *voll;   // Puffer je Block: cap Tokens (erst alle n, dann alle g), belegte Plätze
  float *c0; int64_t *n0;      // je Obergruppe: was seit der letzten Reife ihrer groben Gruppe dazugekommen ist (Summe g n', Tokens)
  float *q;                    // D x D: in welchem Raum der nächste Mittelpunkt gesucht wird, Abstand (x - mz)' q (x - mz)
  long genug;                  // hat ein Block so viele Tokens in A und F, kommt dort nur noch jeder vierte Puffer dazu. Für C zählt jedes Token
  double ks, daempfung;        // Streuung und Krümmung eines Blocks sehen anfangs aus wie die der Obergruppe, so schwer wie ks Tokens. Zur Krümmung kommt daempfung * mittlere Diagonale
  long grat;                   // 1: jede Richtung für sich gebremst, C (A + k * Mittel der Gruppe darüber)^-1. 0: alle gleich, C S^-1 / (Tokens + k)
  double streck, lern, krumm, prior;   // Probe auf frischem Text: wie viel der besten Verlängerung gilt, wie schnell k lernt, so viel zu klein ist die Krümmung aus A und F, Gewicht der Stufe (nats). streck = lern = 0: ohne Probe
  _Atomic long reife[3], verdichtet, kaputt;   // nur zum Zählen
} Rea;
void rea_vor(long P, long N, const float *ruf, const float *n, const Rea *r, int32_t *ab, int32_t *liste, float *aus);
void rea_fuettere(long P, const float *n, const float *g, Rea *r, const int32_t *ab, const int32_t *liste);
