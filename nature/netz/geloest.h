// Ausgerechnete Blöcke (netz/geloest.c) für den Trainingsschritt.
#pragma once
#include "bloecke.h"
typedef struct { Blk wahl; float *w, *A, *C; int64_t *anzahl; } Gel;   // Wahl des Blocks, geltende Matrizen (E x D x D), Summen dieser Runde und Zahl der Tokens
void gel_sammle(long P, long E, const float *n, const float *g, const int32_t *ab, const int32_t *liste, float *A, float *C, int64_t *anzahl);
void gel_vor(long P, long E, const float *n, const float *s, const float *w, const int32_t *ab, const int32_t *liste, float *x);
