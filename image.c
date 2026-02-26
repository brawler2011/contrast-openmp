#include "image.h"
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void skip_whitespace(FILE *fp) {
  int c;
  while ((c = fgetc(fp)) != EOF) {
    if (c == '#') {
      while ((c = fgetc(fp)) != EOF && c != '\n')
        ;
    } else if (!isspace(c)) {
      ungetc(c, fp);
      break;
    }
  }
}

static int read_number(FILE *fp) {
  skip_whitespace(fp);
  int num = 0;
  int c;
  while ((c = fgetc(fp)) != EOF && isdigit(c)) {
    num = num * 10 + (c - '0');
  }
  if (c != EOF) {
    ungetc(c, fp);
  }
  return num;
}

Image *image_load(const char *filename) {
  FILE *fp = fopen(filename, "rb");
  if (!fp) {
    return NULL;
  }

  char magic[3];
  if (fread(magic, 1, 2, fp) != 2) {
    fclose(fp);
    return NULL;
  }
  magic[2] = '\0';

  bool is_grayscale;
  if (strcmp(magic, "P5") == 0) {
    is_grayscale = true;
  } else if (strcmp(magic, "P6") == 0) {
    is_grayscale = false;
  } else {
    fclose(fp);
    return NULL;
  }

  int width = read_number(fp);
  int height = read_number(fp);
  int max_val = read_number(fp);

  fgetc(fp);

  if (width <= 0 || height <= 0 || max_val != 255) {
    fclose(fp);
    return NULL;
  }

  Image *img = (Image *)malloc(sizeof(Image));
  if (!img) {
    fclose(fp);
    return NULL;
  }

  img->width = width;
  img->height = height;
  img->max_val = max_val;
  img->is_grayscale = is_grayscale;

  size_t pixel_size;
  if (is_grayscale) {
    pixel_size = 1;
  } else {
    pixel_size = 3;
  }
  size_t data_size = (size_t)width * height * pixel_size;

  img->data = (uint8_t *)malloc(data_size);
  if (!img->data) {
    free(img);
    fclose(fp);
    return NULL;
  }

  if (fread(img->data, 1, data_size, fp) != data_size) {
    free(img->data);
    free(img);
    fclose(fp);
    return NULL;
  }

  fclose(fp);
  return img;
}

bool image_save(const char *filename, const Image *img) {
  if (!img || !img->data) {
    return false;
  }

  FILE *fp = fopen(filename, "wb");
  if (!fp) {
    return false;
  }

  const char *magic;
  if (img->is_grayscale) {
    magic = "P5";
  } else {
    magic = "P6";
  }
  fprintf(fp, "%s\n%d %d\n%d\n", magic, img->width, img->height, img->max_val);

  size_t pixel_size;
  if (img->is_grayscale) {
    pixel_size = 1;
  } else {
    pixel_size = 3;
  }
  size_t data_size = (size_t)img->width * img->height * pixel_size;

  if (fwrite(img->data, 1, data_size, fp) != data_size) {
    fclose(fp);
    return false;
  }

  fclose(fp);
  return true;
}

void image_free(Image *img) {
  if (img) {
    free(img->data);
    free(img);
  }
}
