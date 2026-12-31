#include "rays.h"
#include <stdlib.h>
#include <string.h>
#if __has_include(<webgpu/ray_query.h>)

bool pt_rays_move(const World *w) {
  if (w->bank->deform) return true;
  for (unsigned j=0;j<w->count;j++) if (w->objects[j].moves) return true;
  return false;
}
// Hair and foliage pose their triangles per instance, cutouts ask a map at each hit, and spheres and
// volumes have trees of their own: all of them keep the rope tree.
bool pt_rays_fit(const World *w) {
  if (!bs_compute()->rays || w->bank->grooms || w->alpha || w->spheres || w->mediums) return false;
  for (unsigned j=0;j<w->count;j++) if (w->objects[j].canopy) return false;
  const char *steps=getenv("BLOODSHOT_SHUTTER_STEPS");
  return !pt_rays_move(w) || (steps && !strcmp(steps,"8"));
}
static void drop_blas(Built *m) {
  for (unsigned k=0;k<ShutterSteps;k++) if (m->blas[k]) { wgpuBlasRelease(m->blas[k]); m->blas[k]=NULL; }
  m->serial=0;
}
void pt_rays_clear(TraceBuffers *b) {
  Rays *r=b->rays;
  if (!r) return;
  for (size_t j=0;j<r->count;j++) drop_blas(r->meshes+j);
  for (unsigned k=0;k<ShutterSteps;k++) if (r->own[k]) wgpuTlasRelease(r->own[k]);
  bs_release(&r->corners);
  bs_release(&r->indices);
  free(r->meshes);
  free(r);
  b->rays=NULL;
}
static float moment(unsigned k) { return (k+.5f)/ShutterSteps; }
// Builds a BLAS for each new mesh, eight for one that bends during the shutter,
// and a TLAS for each moment. One is enough when nothing moves.
const char *pt_rays_build(Compute *g,TraceBuffers *b,const World *w) {
  const Bank *bank=w->bank;
  size_t n=bank->ns/4;
  Rays *r=b->rays;
  if (!r && !(r=b->rays=calloc(1,sizeof *r))) return "cannot keep the acceleration structures";
  // A mesh keeps its BLAS wherever it goes in the bank.
  Built *next=calloc(n,sizeof *next);
  if (!next) return "cannot keep the acceleration structures";
  size_t corners=0,indices=0,builds=0;
  for (size_t j=0;j<n;j++) {
    const Mesh *m=bank->meshes+j;
    Built *own=NULL;
    if (j<r->count && r->meshes[j].serial==m->serial) own=r->meshes+j;
    else for (size_t k=0;k<r->count && !own;k++) if (r->meshes[k].serial==m->serial) own=r->meshes+k;
    if (own && m->serial) { next[j]=*own; *own=(Built){0}; continue; }
    unsigned poses=m->span.count&MotionBit ? ShutterSteps : 1;
    next[j].vertices=m->span.count&CountMask;
    next[j].length=m->span.length;
    corners+=3ull*poses*next[j].vertices;
    indices+=next[j].length;
    builds+=poses;
  }
  for (size_t j=0;j<r->count;j++) drop_blas(r->meshes+j);
  free(r->meshes);
  r->meshes=next;
  r->count=n;
  WGPUBlasBuild *list=calloc(builds+1,sizeof *list);
  float *at=malloc(4*(corners+1));
  uint32_t *ix=malloc(4*(indices+1));
  size_t most=0,counts[ShutterSteps];
  for (unsigned j=0;j<w->count;j++) most+=w->objects[j].mask!=0u;
  unsigned times=pt_rays_move(w) ? ShutterSteps : 1;
  WGPUTlasInstance *instances=malloc(sizeof *instances*(times*most+1));
  const char *err=!list || !at || !ix || !instances ? "cannot stage the acceleration structures" : NULL;
  if (!err && builds) {
    WGPUBufferUsage use=WGPUBufferUsage_CopyDst|WGPUBufferUsage_BlasInput;
    if (!bs_reserve(g,&r->corners,4*corners,use) || !bs_reserve(g,&r->indices,4*indices,use)) err="cannot reserve the acceleration structures";
  }
  if (!err) {
    size_t c=0,i=0,q=0;
    for (size_t j=0;j<n;j++) {
      Built *own=next+j;
      const Mesh *m=bank->meshes+j;
      if (own->serial) continue;
      bool bends=m->span.count&MotionBit;
      const float *v=bank->vertices+8ull*m->span.start;
      memcpy(ix+i,bank->indices+m->span.index,4ull*own->length);
      for (unsigned k=0;k<(bends ? ShutterSteps : 1);k++) {
        own->blas[k]=wgpuDeviceCreateBlas(g->device,own->vertices,own->length,bends);
        list[q++]=(WGPUBlasBuild){own->blas[k],r->corners.handle,12,(uint32_t)(c/3),(uint32_t)i,r->indices.handle};
        float t=bends ? moment(k) : 0;
        const float *then=v+8ull*own->vertices;
        for (uint32_t p=0;p<own->vertices;p++) for (unsigned a=0;a<3;a++)
          at[c++]=bends ? v[8ull*p+a]+t*(then[8ull*p+a]-v[8ull*p+a]) : v[8ull*p+a];
      }
      i+=own->length;
      own->serial=m->serial;
    }
    if (builds) {
      wgpuQueueWriteBuffer(g->queue,r->corners.handle,0,at,4*corners);
      wgpuQueueWriteBuffer(g->queue,r->indices.handle,0,ix,4*indices);
    }
    if (r->capacity<most || r->times!=times) {
      for (unsigned k=0;k<ShutterSteps;k++) if (r->own[k]) { wgpuTlasRelease(r->own[k]); r->own[k]=NULL; }
      r->times=times;
      r->capacity=most<1024 ? 1024 : 2*most;
      for (unsigned k=0;k<times;k++) r->own[k]=wgpuDeviceCreateTlas(g->device,r->capacity);
      for (unsigned k=0;k<ShutterSteps;k++) r->tlas[k]=r->own[k<times ? k : 0];
    }
    size_t p=0;
    for (unsigned k=0;k<times;k++) {
      for (unsigned j=0;j<w->count;j++) {
        const Object *o=w->objects+j;
        if (!o->mask) continue;
        const Built *own=next+o->mesh;
        Pose s=at_time(o,moment(k));
        instances[p++]=(WGPUTlasInstance){own->blas[k] ? own->blas[k] : own->blas[0],
          {s.b.x.x,s.b.y.x,s.b.z.x,s.o.x, s.b.x.y,s.b.y.y,s.b.z.y,s.o.y, s.b.x.z,s.b.y.z,s.b.z.z,s.o.z},j,o->mask&255u};
      }
      counts[k]=most;
    }
    WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
    wgpuCommandEncoderBuildAccelerationStructures(enc,list,q,r->own,counts,times,instances);
    WGPUCommandBuffer cb=wgpuCommandEncoderFinish(enc,NULL);
    wgpuCommandEncoderRelease(enc);
    if (cb) { wgpuQueueSubmit(g->queue,1,&cb); wgpuCommandBufferRelease(cb); }
    else err="cannot grow the acceleration structures";
  }
  free(list);
  free(at);
  free(ix);
  free(instances);
  return err;
}
#endif
