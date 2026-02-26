#include "contrast.h"
#include "image.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char *input_file;
  char *output_file;
  ContrastParams contrast_params;
} Args;

void print_usage(const char *prog_name) {
  fprintf(stderr, "Usage: %s --in <image> --out <image> [options]\n",
          prog_name);
  fprintf(stderr, "Options:\n");
  fprintf(stderr, "  --in <image>\n");
  fprintf(stderr, "  --out <image>\n");
  fprintf(stderr, "  --coef <float>              [0.0, 0.5) (default: 0.0)\n");
  fprintf(stderr, "  --realization <1|2|3>       \n");
  fprintf(stderr, "  --num_threads <int>         \n");
  fprintf(stderr, "  --schedule <static|dynamic> \n");
  fprintf(stderr, "  --chunk_size <int>          \n");
}

bool parse_args(int argc, char *argv[], Args *args) {
  args->input_file = NULL;
  args->output_file = NULL;
  args->contrast_params.coef = 0.0f;
  args->contrast_params.mode = REALIZATION_SINGLE;
  args->contrast_params.num_threads = 0;
  args->contrast_params.schedule = SCHEDULE_STATIC;
  args->contrast_params.chunk_size = -1;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
      args->input_file = argv[++i];
    } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
      args->output_file = argv[++i];
    } else if (strcmp(argv[i], "--coef") == 0 && i + 1 < argc) {
      args->contrast_params.coef = atof(argv[++i]);
      if (args->contrast_params.coef < 0.0f ||
          args->contrast_params.coef >= 0.5f) {
        fprintf(stderr, "Error: --coef must be in range [0.0, 0.5)\n");
        return false;
      }
    } else if (strcmp(argv[i], "--realization") == 0 && i + 1 < argc) {
      int mode = atoi(argv[++i]);
      if (mode < 1 || mode > 3) {
        fprintf(stderr, "Error: --realization must be 1, 2, or 3\n");
        return false;
      }
      args->contrast_params.mode = (RealizationMode)mode;
    } else if (strcmp(argv[i], "--num_threads") == 0 && i + 1 < argc) {
      args->contrast_params.num_threads = atoi(argv[++i]);
      if (args->contrast_params.num_threads < 0) {
        fprintf(stderr, "Error: --num_threads must be >= 0\n");
        return false;
      }
    } else if (strcmp(argv[i], "--schedule") == 0 && i + 1 < argc) {
      i++;
      if (strcmp(argv[i], "static") == 0) {
        args->contrast_params.schedule = SCHEDULE_STATIC;
      } else if (strcmp(argv[i], "dynamic") == 0) {
        args->contrast_params.schedule = SCHEDULE_DYNAMIC;
      } else {
        fprintf(stderr, "Error: --schedule must be 'static' or 'dynamic'\n");
        return false;
      }
    } else if (strcmp(argv[i], "--chunk_size") == 0 && i + 1 < argc) {
      args->contrast_params.chunk_size = atoi(argv[++i]);
      if (args->contrast_params.chunk_size < -1) {
        fprintf(stderr, "Error: --chunk_size must be >= 0\n");
        return false;
      }
    } else {
      fprintf(stderr, "Error: Unknown argument '%s'\n", argv[i]);
      return false;
    }
  }

  if (!args->input_file || !args->output_file) {
    fprintf(stderr, "Error: --in and --out are required\n");
    return false;
  }

  return true;
}

int main(int argc, char *argv[]) {
  Args args;

  if (!parse_args(argc, argv, &args)) {
    print_usage(argv[0]);
    return 1;
  }

  Image *img = image_load(args.input_file);
  if (!img) {
    fprintf(stderr, "Error: Failed to load image '%s'\n", args.input_file);
    return 1;
  }

  double time = enhance_contrast(img, &args.contrast_params);

  int actual_threads = 1;
  if (args.contrast_params.mode != REALIZATION_SINGLE) {
    if (args.contrast_params.num_threads > 0) {
      actual_threads = args.contrast_params.num_threads;
    } else {
      actual_threads = omp_get_max_threads();
    }
  }

  printf("Time (%i threads): %lg\n", actual_threads, time);

  if (!image_save(args.output_file, img)) {
    fprintf(stderr, "Error: Failed to save image '%s'\n", args.output_file);
    image_free(img);
    return 1;
  }

  image_free(img);
  return 0;
}
