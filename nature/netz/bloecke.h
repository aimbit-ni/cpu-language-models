// Gemeinsame Beschreibung der Blockschicht (netz/bloecke.c) für den Trainingsschritt.
#pragma once
#define BH 128   // Neuronen je Block
typedef struct { long E1, E2; float *z1, *b1, *z2, *b2, *w, *v; } Blk;   // Zentren und Ausgleich (grob, fein), Gewichte E x (BH x D hin, BH x D zurück), v: eine Zahl je Zeile fürs Lernen
void blk_sortiere(long N, const int32_t *wer, long E, int32_t *ab, int32_t *liste);
void blk_anfang(long N, const float *n, const Blk *k);
void blk_waehle(long P, long N, const float *n, const Blk *k, int32_t *wer);
void blk_folge(long P, const float *n, const Blk *k, const int32_t *ab, const int32_t *liste, float rate, float eta);
void blk_vor(long P, long E, const float *n, const float *w, const int32_t *ab, const int32_t *liste, float *x, float *h);
void blk_rueck(long P, long E, const float *n, const float *s, const Blk *k, const int32_t *ab, const int32_t *liste, const float *h, float *g, float lr, float *gw_aus);
