// Acceleration structures for the ray-tracing units of the card, instead of
// the rope tree. Needs the wgpu-native of scripts/wgpu-ray-query: without its
// header, `Compute.rays` stays false and nothing here is called.
//
// A ray query has no time. A camera that moves is exact, because only its rays
// change. Instances and meshes that move keep the rope tree, unless
// BLOODSHOT_SHUTTER_STEPS=8 asks for eight still moments of the shutter.
#pragma once
#include "packet.h"
enum { ShutterSteps=8, TlasBinding=16 };
#if __has_include(<webgpu/ray_query.h>)
#include <webgpu/ray_query.h>
typedef struct {
  uint64_t serial; // of the Mesh that it was built from
  uint32_t vertices,length;
  WGPUBlas blas[ShutterSteps]; // only the first, unless the mesh bends during the shutter
} Built;
typedef struct Rays {
  Built *meshes;
  size_t count;
  Storage corners,indices;
  WGPUTlas own[ShutterSteps],tlas[ShutterSteps]; // the same one eight times when nothing moves
  uint32_t capacity,times;
} Rays;
bool pt_rays_fit(const World *w);
bool pt_rays_move(const World *w); // something other than the camera
const char *pt_rays_build(Compute *g,TraceBuffers *b,const World *w);
void pt_rays_clear(TraceBuffers *b);
static inline const void *const *pt_rays_tlas(const TraceBuffers *b) { return (const void *const *)b->rays->tlas; }
#else
static inline bool pt_rays_fit(const World *) { return false; }
static inline bool pt_rays_move(const World *) { return false; }
static inline const char *pt_rays_build(Compute *,TraceBuffers *,const World *) { return "ray queries are not in this build"; }
static inline void pt_rays_clear(TraceBuffers *) {}
static inline const void *const *pt_rays_tlas(const TraceBuffers *) { return NULL; }
#endif
