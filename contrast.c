#include "contrast.h"
#include "image.h"
#include <omp.h>
#include <stdint.h>

#define HISTOGRAM_SIZE 256

#define OPTIMAL_CHUNK_SIZE_STATIC 16
#define OPTIMAL_CHUNK_SIZE_DYNAMIC 16

static inline float rgb_to_y(float r, float g, float b) {
  return 0.299f * r + 0.587f * g + 0.114f * b;
}

static inline float rgb_to_cb(float r, float g, float b) {
  return -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
}

static inline float rgb_to_cr(float r, float g, float b) {
  return 0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;
}

static inline float ycbcr_to_r(float y, float cr) { return y + 1.402f * cr; }

static inline float ycbcr_to_g(float y, float cb, float cr) {
  return y - 0.344136f * cb - 0.714136f * cr;
}

static inline float ycbcr_to_b(float y, float cb) { return y + 1.772f * cb; }

static inline uint8_t clamp_to_byte(float val) {
  return (val < 0.0f) ? 0 : (val > 255.0f) ? 255 : (uint8_t)(val + 0.5f);
}

static void calculate_bounds(const int *histogram, int total_pixels, float coef,
                             int *min_y, int *max_y) {
  int ignore_count = (int)(total_pixels * coef);

  int cumsum = 0;
  *min_y = 0;
  for (int i = 0; i < HISTOGRAM_SIZE; i++) {
    cumsum += histogram[i];
    if (cumsum > ignore_count) {
      *min_y = i;
      break;
    }
  }

  cumsum = 0;
  *max_y = 255;
  for (int i = HISTOGRAM_SIZE - 1; i >= 0; i--) {
    cumsum += histogram[i];
    if (cumsum > ignore_count) {
      *max_y = i;
      break;
    }
  }

  if (*min_y >= *max_y) {
    *min_y = 0;
    *max_y = 255;
  }
}

static inline float stretch_y(float y, int min_y, int max_y) {
  if (min_y == max_y) {
    return y;
  }

  float stretched = (y - min_y) * 255.0f / (max_y - min_y);

  if (stretched < 0.0f) {
    stretched = 0.0f;
  }
  if (stretched > 255.0f) {
    stretched = 255.0f;
  }

  return stretched;
}

static inline void process_histogram_row(int y, int width, uint8_t *data,
                                         bool is_grayscale, int *local_hist) {
  if (is_grayscale) {
    for (int x = 0; x < width; x++) {
      int idx = y * width + x;
      local_hist[data[idx]]++;
    }
  } else {
    for (int x = 0; x < width; x++) {
      int idx = (y * width + x) * 3;
      float r = data[idx];
      float g = data[idx + 1];
      float b = data[idx + 2];
      float y_val = rgb_to_y(r, g, b);
      int y_int = clamp_to_byte(y_val);
      local_hist[y_int]++;
    }
  }
}

static inline void process_stretch_row(int y, int width, uint8_t *data,
                                       bool is_grayscale, int min_y,
                                       int max_y) {
  if (is_grayscale) {
    for (int x = 0; x < width; x++) {
      int idx = y * width + x;
      uint8_t gray = data[idx];
      float stretched = stretch_y(gray, min_y, max_y);
      data[idx] = (uint8_t)(stretched + 0.5f);
    }
  } else {
    for (int x = 0; x < width; x++) {
      int idx = (y * width + x) * 3;
      float r = data[idx];
      float g = data[idx + 1];
      float b = data[idx + 2];

      float y_comp = rgb_to_y(r, g, b);
      float cb = rgb_to_cb(r, g, b);
      float cr = rgb_to_cr(r, g, b);

      y_comp = stretch_y(y_comp, min_y, max_y);

      cb -= 128.0f;
      cr -= 128.0f;
      r = ycbcr_to_r(y_comp, cr);
      g = ycbcr_to_g(y_comp, cb, cr);
      b = ycbcr_to_b(y_comp, cb);

      data[idx] = clamp_to_byte(r);
      data[idx + 1] = clamp_to_byte(g);
      data[idx + 2] = clamp_to_byte(b);
    }
  }
}

static double enhance_contrast_single(Image *img, float coef) {
  double start_time = omp_get_wtime();

  int total_pixels = img->width * img->height;

  int histogram[HISTOGRAM_SIZE] = {0};

  for (int y = 0; y < img->height; y++) {
    for (int x = 0; x < img->width; x++) {
      RGB rgb = image_get_pixel(img, x, y);
      YCbCr ycbcr = rgb_to_ycbcr(rgb);
      int y_val = (int)(ycbcr.y + 0.5f);
      if (y_val < 0) {
        y_val = 0;
      }
      if (y_val > 255) {
        y_val = 255;
      }
      histogram[y_val]++;
    }
  }

  int min_y, max_y;
  calculate_bounds(histogram, total_pixels, coef, &min_y, &max_y);

  for (int y = 0; y < img->height; y++) {
    for (int x = 0; x < img->width; x++) {
      RGB rgb = image_get_pixel(img, x, y);
      YCbCr ycbcr = rgb_to_ycbcr(rgb);
      ycbcr.y = stretch_y(ycbcr.y, min_y, max_y);
      rgb = ycbcr_to_rgb(ycbcr);
      image_set_pixel(img, x, y, rgb);
    }
  }

  double end_time = omp_get_wtime();
  return (end_time - start_time) * 1000.0;
}

static double enhance_contrast_omp_auto(Image *img, float coef, int num_threads,
                                        ScheduleType schedule, int chunk_size) {
  if (num_threads > 0) {
    omp_set_num_threads(num_threads);
  }

  if (chunk_size < 0) {
    chunk_size = (schedule == SCHEDULE_STATIC) ? OPTIMAL_CHUNK_SIZE_STATIC
                                               : OPTIMAL_CHUNK_SIZE_DYNAMIC;
  }

  double start_time = omp_get_wtime();

  int total_pixels = img->width * img->height;
  int width = img->width;
  int height = img->height;
  uint8_t *data = img->data;
  bool is_grayscale = img->is_grayscale;

  int histogram[HISTOGRAM_SIZE] = {0};

#pragma omp parallel
  {
    int local_hist[HISTOGRAM_SIZE] = {0};

    if (schedule == SCHEDULE_STATIC) {
      if (chunk_size == 0) {
#pragma omp for schedule(static) nowait
        for (int y = 0; y < height; y++) {
          process_histogram_row(y, width, data, is_grayscale, local_hist);
        }
      } else {
#pragma omp for schedule(static, chunk_size) nowait
        for (int y = 0; y < height; y++) {
          process_histogram_row(y, width, data, is_grayscale, local_hist);
        }
      }
    } else {
      if (chunk_size == 0) {
#pragma omp for schedule(dynamic) nowait
        for (int y = 0; y < height; y++) {
          process_histogram_row(y, width, data, is_grayscale, local_hist);
        }
      } else {
#pragma omp for schedule(dynamic, chunk_size) nowait
        for (int y = 0; y < height; y++) {
          process_histogram_row(y, width, data, is_grayscale, local_hist);
        }
      }
    }

    for (int i = 0; i < HISTOGRAM_SIZE; i++) {
      if (local_hist[i] > 0) {
#pragma omp atomic
        histogram[i] += local_hist[i];
      }
    }
  }

  int min_y, max_y;
  calculate_bounds(histogram, total_pixels, coef, &min_y, &max_y);

  if (schedule == SCHEDULE_STATIC) {
    if (chunk_size == 0) {
#pragma omp parallel for schedule(static)
      for (int y = 0; y < height; y++) {
        process_stretch_row(y, width, data, is_grayscale, min_y, max_y);
      }
    } else {
#pragma omp parallel for schedule(static, chunk_size)
      for (int y = 0; y < height; y++) {
        process_stretch_row(y, width, data, is_grayscale, min_y, max_y);
      }
    }
  } else {
    if (chunk_size == 0) {
#pragma omp parallel for schedule(dynamic)
      for (int y = 0; y < height; y++) {
        process_stretch_row(y, width, data, is_grayscale, min_y, max_y);
      }
    } else {
#pragma omp parallel for schedule(dynamic, chunk_size)
      for (int y = 0; y < height; y++) {
        process_stretch_row(y, width, data, is_grayscale, min_y, max_y);
      }
    }
  }

  double end_time = omp_get_wtime();
  return (end_time - start_time) * 1000.0;
}

static double enhance_contrast_omp_manual(Image *img, float coef,
                                          int num_threads,
                                          ScheduleType schedule,
                                          int chunk_size) {
  if (num_threads > 0) {
    omp_set_num_threads(num_threads);
  }

  double start_time = omp_get_wtime();

  int total_pixels = img->width * img->height;
  int width = img->width;
  int height = img->height;
  uint8_t *data = img->data;
  bool is_grayscale = img->is_grayscale;

  int histogram[HISTOGRAM_SIZE] = {0};

  int chunk = 1;
  if (chunk_size < 0) {
    chunk = (schedule == SCHEDULE_STATIC) ? OPTIMAL_CHUNK_SIZE_STATIC
                                          : OPTIMAL_CHUNK_SIZE_DYNAMIC;
  } else if (chunk_size == 0) {
    int p = (num_threads > 0) ? num_threads : omp_get_max_threads();
    chunk = height / p;
  } else {
    chunk = chunk_size;
  }

  int next_row_hist = 0;

#pragma omp parallel
  {
    int local_hist[HISTOGRAM_SIZE] = {0};
    int thread_id = omp_get_thread_num();
    int num_threads_actual = omp_get_num_threads();

    if (schedule == SCHEDULE_STATIC) {
      for (int start_row = thread_id * chunk; start_row < height;
           start_row += num_threads_actual * chunk) {
        int end_row = start_row + chunk;
        if (end_row > height) {
          end_row = height;
        }

        for (int y = start_row; y < end_row; y++) {
          process_histogram_row(y, width, data, is_grayscale, local_hist);
        }
      }
    } else {
      while (true) {
        int start_row;
#pragma omp atomic capture
        {
          start_row = next_row_hist;
          next_row_hist += chunk;
        }

        if (start_row >= height) {
          break;
        }

        int end_row = start_row + chunk;
        if (end_row > height) {
          end_row = height;
        }

        for (int y = start_row; y < end_row; y++) {
          process_histogram_row(y, width, data, is_grayscale, local_hist);
        }
      }
    }

    for (int i = 0; i < HISTOGRAM_SIZE; i++) {
      if (local_hist[i] > 0) {
#pragma omp atomic
        histogram[i] += local_hist[i];
      }
    }
  }

  int min_y, max_y;
  calculate_bounds(histogram, total_pixels, coef, &min_y, &max_y);

  int next_row_stretch = 0;

#pragma omp parallel
  {
    int thread_id = omp_get_thread_num();
    int num_threads_actual = omp_get_num_threads();

    if (schedule == SCHEDULE_STATIC) {
      for (int start_row = thread_id * chunk; start_row < height;
           start_row += num_threads_actual * chunk) {
        int end_row = start_row + chunk;
        if (end_row > height) {
          end_row = height;
        }

        for (int y = start_row; y < end_row; y++) {
          process_stretch_row(y, width, data, is_grayscale, min_y, max_y);
        }
      }
    } else {
      while (true) {
        int start_row;
#pragma omp atomic capture
        {
          start_row = next_row_stretch;
          next_row_stretch += chunk;
        }

        if (start_row >= height) {
          break;
        }

        int end_row = start_row + chunk;
        if (end_row > height) {
          end_row = height;
        }

        for (int y = start_row; y < end_row; y++) {
          process_stretch_row(y, width, data, is_grayscale, min_y, max_y);
        }
      }
    }
  }

  double end_time = omp_get_wtime();
  return (end_time - start_time) * 1000.0;
}

double enhance_contrast(Image *img, const ContrastParams *params) {
  switch (params->mode) {
  case REALIZATION_SINGLE:
    return enhance_contrast_single(img, params->coef);

  case REALIZATION_OMP_AUTO:
    return enhance_contrast_omp_auto(img, params->coef, params->num_threads,
                                     params->schedule, params->chunk_size);

  case REALIZATION_OMP_MANUAL:
    return enhance_contrast_omp_manual(img, params->coef, params->num_threads,
                                       params->schedule, params->chunk_size);

  default:
    return -1.0;
  }
}
