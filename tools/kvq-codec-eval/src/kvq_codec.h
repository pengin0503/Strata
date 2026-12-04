// kvq_codec.h - the Stage 0 CPU reference codec of the K2V1 transform, now a
// thin include of the engine's shared host reference:
//
//     engine/src/inkling2/ink_kvq_codec.h
//
// Stage 2 moved the arithmetic there so the offline tool, the engine's host
// reference fit and the PC A/B "GPU fit vs reference fit" comparison all
// compile the SAME code (no second copy that can drift).  The public API is
// unchanged; every `kvq::Table` / `kvq::fit_rows` / ... symbol the tool uses is
// declared by the included header.
//
// This tool is built with the system C++ compiler only; it never includes an
// engine/HIP header.  Keep it that way: the include below must stay a plain
// host header.
//
// MIT License - Copyright (c) 2026 JetBrains-Hardware (reference design)
//               Copyright (c) 2026 Strata contributors (this standalone port)
#pragma once

#include "../../../engine/src/inkling2/ink_kvq_codec.h"
