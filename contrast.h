#ifndef ALGO_H
#define ALGO_H

#include "image.h"

typedef enum {
  REALIZATION_SINGLE = 1,
  REALIZATION_OMP_AUTO = 2,
  REALIZATION_OMP_MANUAL = 3
} RealizationMode;

typedef enum { SCHEDULE_STATIC, SCHEDULE_DYNAMIC } ScheduleType;

typedef struct {
  float coef;
  RealizationMode mode;
  int num_threads;
  ScheduleType schedule;
  int chunk_size;
} ContrastParams;

double enhance_contrast(Image *img, const ContrastParams *params);

#endif
