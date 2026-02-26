#ifndef IMAGE_H
#define IMAGE_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
  uint8_t r;
  uint8_t g;
  uint8_t b;
} RGB;

typedef struct {
  float y;
  float cb;
  float cr;
} YCbCr;

typedef struct {
  int width;
  int height;
  int max_val;
  bool is_grayscale;
  uint8_t *data;
} Image;

Image *image_load(const char *filename);
bool image_save(const char *filename, const Image *img);
void image_free(Image *img);

static inline YCbCr rgb_to_ycbcr(RGB rgb) {
  YCbCr ycbcr;

  float r = rgb.r;
  float g = rgb.g;
  float b = rgb.b;

  ycbcr.y = 0.299f * r + 0.587f * g + 0.114f * b;
  ycbcr.cb = -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
  ycbcr.cr = 0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;

  return ycbcr;
}

static inline RGB ycbcr_to_rgb(YCbCr ycbcr) {
  RGB rgb;

  float y = ycbcr.y;
  float cb = ycbcr.cb - 128.0f;
  float cr = ycbcr.cr - 128.0f;

  float r = y + 1.402f * cr;
  float g = y - 0.344136f * cb - 0.714136f * cr;
  float b = y + 1.772f * cb;

  if (r < 0.0f) {
    rgb.r = 0;
  } else if (r > 255.0f) {
    rgb.r = 255;
  } else {
    rgb.r = (uint8_t)(r + 0.5f);
  }

  if (g < 0.0f) {
    rgb.g = 0;
  } else if (g > 255.0f) {
    rgb.g = 255;
  } else {
    rgb.g = (uint8_t)(g + 0.5f);
  }

  if (b < 0.0f) {
    rgb.b = 0;
  } else if (b > 255.0f) {
    rgb.b = 255;
  } else {
    rgb.b = (uint8_t)(b + 0.5f);
  }

  return rgb;
}

static inline RGB image_get_pixel(const Image *img, int x, int y) {
  RGB rgb;

  if (img->is_grayscale) {
    int idx = y * img->width + x;
    uint8_t gray = img->data[idx];
    rgb.r = gray;
    rgb.g = gray;
    rgb.b = gray;
  } else {
    int idx = (y * img->width + x) * 3;
    rgb.r = img->data[idx];
    rgb.g = img->data[idx + 1];
    rgb.b = img->data[idx + 2];
  }

  return rgb;
}

static inline void image_set_pixel(Image *img, int x, int y, RGB rgb) {
  if (img->is_grayscale) {
    int idx = y * img->width + x;
    YCbCr ycbcr = rgb_to_ycbcr(rgb);
    if (ycbcr.y < 0.0f) {
      img->data[idx] = 0;
    } else if (ycbcr.y > 255.0f) {
      img->data[idx] = 255;
    } else {
      img->data[idx] = (uint8_t)(ycbcr.y + 0.5f);
    }
  } else {
    int idx = (y * img->width + x) * 3;
    img->data[idx] = rgb.r;
    img->data[idx + 1] = rgb.g;
    img->data[idx + 2] = rgb.b;
  }
}

#endif
