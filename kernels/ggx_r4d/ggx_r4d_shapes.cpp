/* ggx_r4d_shapes.cpp -- the operand descriptions (RadShapeFn) of ggx_r4d's rows: stock libr4d's
 * shape helpers (pack/vendor/libr4d/rad_gpu_shapes.h, kernelcommon in the tree) and the GGUF block
 * family's own (r4d_ds41_ggml_shapes.inc, the series' K1), included as stock r4d_shapes.cpp
 * includes them.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Erik Andersen. Derived from Radiance's libr4d/r4d_shapes.cpp (Copyright 2026
 * Deadcode and the radiance contributors, Apache-2.0); see NOTICE.
 */
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "r4d_plugin.h"
#include "rad_sample.h"
#include "rad_kv_fp8.h"

#define RAD_SHAPES_PFX    r4d
#define RAD_SHAPES_UPFX   R4D
#define RAD_SHAPES_IS_R4D 1

#include "rad_gpu_shapes.h"

#define R4D_PICK RAD_SHAPE_PICK
#include "r4d_ds41_ggml_shapes.inc"
