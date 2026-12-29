// What ray_query.rs adds to wgpu.h: the acceleration structures of a ray query.
// wgpu.h has the feature (WGPUNativeFeature_RayQuery) and no way to build them.
#pragma once
#include <webgpu/wgpu.h>
typedef struct Blas const *WGPUBlas;
typedef struct Tlas const *WGPUTlas;
typedef struct {
  WGPUBlas blas;
  WGPUBuffer vertices; // three floats at the start of each stride
  uint64_t stride;
  uint32_t first_vertex,first_index;
  WGPUBuffer indices; // uint32
} WGPUBlasBuild;
typedef struct {
  WGPUBlas blas;
  float rows[12]; // object to world, row-major 3x4
  uint32_t id,mask;
} WGPUTlasInstance;
#define WGPUBufferUsage_BlasInput ((WGPUBufferUsage)1<<10)
WGPUBlas wgpuDeviceCreateBlas(WGPUDevice,uint32_t vertices,uint32_t indices,WGPUBool fast_build);
WGPUTlas wgpuDeviceCreateTlas(WGPUDevice,uint32_t max_instances);
void wgpuBlasRelease(WGPUBlas);
void wgpuTlasRelease(WGPUTlas);
// Builds each BLAS and then each TLAS, which takes the next counts[i] instances.
void wgpuCommandEncoderBuildAccelerationStructures(WGPUCommandEncoder,const WGPUBlasBuild *,size_t,const WGPUTlas *,const size_t *counts,size_t,const WGPUTlasInstance *);
WGPUBindGroup wgpuDeviceCreateBindGroupWithTlas(WGPUDevice,const WGPUBindGroupDescriptor *,uint32_t first_binding,const WGPUTlas *,size_t);
