// Headless compute, independent of the UI swapchain and its submission
// deadline. A thread owns its device and pipelines. Callers own all buffers.
#pragma once
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#include <stdint.h>
#include <stddef.h>

typedef struct {
  WGPUInstance instance;
  WGPUDevice device;
  WGPUQueue queue;
  bool software;
  bool rays; // ray queries are on: trace/gpu/rays.h
  size_t storage_limit; // 0 for the portable one
  char adapter[256];
  char error[2048];
} Compute;

typedef struct {
  WGPUBuffer handle;
  size_t size;
} Storage;

typedef struct {
  WGPUBindGroupEntry entries[6];
  unsigned count;
  const void *const *tlas; // trace/gpu/rays.h
  unsigned tlas_count,tlas_binding;
} Extras;
typedef struct {
  Storage storage;
  size_t offset;
} Binding;
#define BS_STORAGE_LIMIT (128ull << 20)
#pragma GCC visibility push(hidden)
Compute *bs_compute(void);
// The largest storage binding of this device: 128 MiB at least, and up to 1 GiB if the adapter has it.
static inline size_t bs_storage_limit(const Compute *g) { return g && g->storage_limit ? g->storage_limit : BS_STORAGE_LIMIT; }
uint32_t bs_compute_max_texture_2d(void);
WGPUComputePipeline bs_pipeline(Compute *gpu,const WGPUShaderModuleDescriptor *md,const char *entry);
WGPUComputePipeline bs_wgsl(Compute *gpu,const char *source,const char *entry);
void bs_release(Storage *buf);
bool bs_reserve(Compute *gpu,Storage *buf,size_t size,WGPUBufferUsage usage);
bool bs_upload(Compute *gpu,Storage *buf,const void *bytes,size_t size);
void bs_push(Compute *gpu);
bool bs_pop(Compute *gpu);
bool bs_dispatch(Compute *gpu,WGPUCommandEncoder enc,WGPUComputePipeline pipe,
                 const Binding *args,unsigned count,unsigned nx,unsigned ny,unsigned nz);
bool bs_dispatch_mask(Compute *gpu,WGPUCommandEncoder enc,WGPUComputePipeline pipe,
                      const Binding *args,unsigned mask,unsigned nx,unsigned ny,unsigned nz);
bool bs_dispatch_inputs(Compute *gpu,WGPUCommandEncoder enc,WGPUComputePipeline pipe,
                        const Binding *args,unsigned mask,const Extras *extra,unsigned nx,unsigned ny,unsigned nz);
bool bs_read(Compute *gpu,WGPUCommandEncoder enc,Storage from,Storage staging,void *result,size_t n);
bool bs_read_rect(Compute *gpu,WGPUCommandEncoder enc,Storage from,Storage staging,void *result,
                  size_t row_bytes,size_t x_off,size_t y_off,size_t copy_bytes,unsigned rows);
#pragma GCC visibility pop
