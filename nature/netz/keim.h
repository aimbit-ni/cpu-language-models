// Keimzentrum (netz/keim.c) für den Trainingsschritt: Wahl in zwei Stufen, jede grobe Gruppe hat beliebig viele Blöcke.
#pragma once
#include <stdint.h>
#define RUND32(n) (((n) + 31) / 32 * 32)      // die Matrix-Einheit rechnet in Schritten von 32
typedef struct {
  long E1, zahl, top;                        // grobe Gruppen, Blöcke, so viele Blöcke rechnen für jedes Token (die nächsten seiner Gruppe)
  const int32_t *ab, *blatt;                 // feine Zentren der Gruppe c: Stellen ab[c] .. ab[c + 1] - 1, blatt[Stelle]: Nummer des Blocks
  const __fp16 *z1, *z2; const float *v1, *v2;   // Zentren (schon mal Maß) in halber Genauigkeit und gedreht: D x RUND32(E1) und je Gruppe D x RUND32(ihre Zahl), dazu ein Abzug je Zentrum
  const __fp16 *h;                           // Matrizen der Blöcke in halber Genauigkeit, gedreht und mal 8 (E x D x D, siehe keim_halb)
  float tau;                                 // Gewichte der nächsten Blöcke: Softmax der Nähe / tau
  const int32_t *tafel; const float *tafel_p;   // NULL: gewählt wird nach dem Endzustand n. Sonst nach dem gelesenen Token: tafel[Rang * top + i] ist sein i-ter Block, tafel_p das Gewicht
  const float *taf; long null;               // taf: gewählt wird nach dem Paar der letzten zwei Tokens (attention/merkmale.c, taf sind deren Vektoren), das Merkmal rechnet der Aufrufer. null 1: Gibt es `ein` Stellen davor noch nichts, rechnet der Baum dort gar nicht mit
  long zurueck, ein, wuerfel;                // wuerfel 1 (Gegenprobe): jedes Token kommt in irgendeinen Block, egal was es ist. Sonst: gewählt wird nach Zustand oder Token der Stelle `zurueck` davor, gerechnet mit dem Zustand der Stelle `ein` davor (am Anfang der Sequenz die erste)
  int32_t *wer; float *p;                    // Ergebnis der Wahl: wer[i * N + Token] ist der i-te Block, p sein Gewicht. Wird im Trainingsschritt gefüllt
} Keim;
void keim_waehle(long P, long N, const float *n, const Keim *k, int32_t *wer, float *p);
void keim_wahl(long P, long B, long T, const float *ruf, const uint16_t *text, const int64_t *start, const Keim *k);   // füllt k->wer und k->p für B Sequenzen. ruf: wonach gewählt wird (Endzustände oder Paare)
void keim_weiter(long t0, long N, const Keim *k, const float *ruf, const float *n, const uint16_t *text, float *y);   // zum Antworten: wählt und rechnet auf einem Kern, Token für Token
void keim_vor(long P, long E, long T, long ein, long N, const float *n, const __fp16 *h, const int32_t *ab, const int32_t *liste, const float *p, float *y);   // y += p W_e n
