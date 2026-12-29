//! Acceleration structures of a ray query, for C. wgpu-core has them; wgpu.h has only the feature.
use crate::*;

pub struct Blas {
    context: Arc<Context>,
    id: id::BlasId,
    size: wgt::BlasTriangleGeometrySizeDescriptor,
}
impl Drop for Blas {
    fn drop(&mut self) {
        if !thread::panicking() {
            self.context.blas_drop(self.id);
        }
    }
}
pub struct Tlas {
    context: Arc<Context>,
    id: id::TlasId,
}
impl Drop for Tlas {
    fn drop(&mut self) {
        if !thread::panicking() {
            self.context.tlas_drop(self.id);
        }
    }
}

/// One mesh: a vertex is three floats at the start of each `stride`, and indices are u32.
#[repr(C)]
pub struct BlasBuild {
    blas: *const Blas,
    vertices: native::WGPUBuffer,
    stride: u64,
    first_vertex: u32,
    first_index: u32,
    indices: native::WGPUBuffer,
}
/// `rows` is object to world, a row-major 3x4 matrix.
#[repr(C)]
pub struct Instance {
    blas: *const Blas,
    rows: [f32; 12],
    id: u32,
    mask: u32,
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateBlas(
    device: native::WGPUDevice,
    vertices: u32,
    indices: u32,
    quick: native::WGPUBool,
) -> *const Blas {
    let device = device.as_ref().expect("invalid device");
    let size = wgt::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgt::VertexFormat::Float32x3,
        vertex_count: vertices,
        index_format: Some(wgt::IndexFormat::Uint32),
        index_count: Some(indices),
        flags: wgt::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let desc = wgt::CreateBlasDescriptor {
        label: None,
        flags: if quick != 0 {
            wgt::AccelerationStructureFlags::PREFER_FAST_BUILD
        } else {
            wgt::AccelerationStructureFlags::PREFER_FAST_TRACE
        },
        update_mode: wgt::AccelerationStructureUpdateMode::Build,
    };
    let sizes = wgt::BlasGeometrySizeDescriptors::Triangles {
        descriptors: vec![size.clone()],
    };
    let (id, _, error) = device.context.device_create_blas(device.id, &desc, sizes, None);
    if let Some(cause) = error {
        handle_error(&device.error_sink, cause, None, "wgpuDeviceCreateBlas");
    }
    Arc::into_raw(Arc::new(Blas {
        context: device.context.clone(),
        id,
        size,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateTlas(device: native::WGPUDevice, most: u32) -> *const Tlas {
    let device = device.as_ref().expect("invalid device");
    let desc = wgt::CreateTlasDescriptor {
        label: None,
        max_instances: most,
        flags: wgt::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgt::AccelerationStructureUpdateMode::Build,
    };
    let (id, error) = device.context.device_create_tlas(device.id, &desc, None);
    if let Some(cause) = error {
        handle_error(&device.error_sink, cause, None, "wgpuDeviceCreateTlas");
    }
    Arc::into_raw(Arc::new(Tlas {
        context: device.context.clone(),
        id,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wgpuBlasRelease(blas: *const Blas) {
    Arc::decrement_strong_count(blas);
}
#[no_mangle]
pub unsafe extern "C" fn wgpuTlasRelease(tlas: *const Tlas) {
    Arc::decrement_strong_count(tlas);
}

/// Builds each BLAS and then each TLAS. TLAS `i` takes the next `counts[i]` of `instances`.
#[no_mangle]
pub unsafe extern "C" fn wgpuCommandEncoderBuildAccelerationStructures(
    encoder: native::WGPUCommandEncoder,
    builds: *const BlasBuild,
    build_count: usize,
    tlas_list: *const *const Tlas,
    counts: *const usize,
    tlas_count: usize,
    instances: *const Instance,
) {
    let encoder = encoder.as_ref().expect("invalid encoder");
    let blas_list = make_slice(builds, build_count).iter().map(|b| {
        let blas = b.blas.as_ref().expect("invalid blas");
        wgc::ray_tracing::BlasBuildEntry {
            blas_id: blas.id,
            geometries: wgc::ray_tracing::BlasGeometries::TriangleGeometries(Box::new(
                std::iter::once(wgc::ray_tracing::BlasTriangleGeometry {
                    size: &blas.size,
                    vertex_buffer: b.vertices.as_ref().expect("invalid vertices").id,
                    index_buffer: Some(b.indices.as_ref().expect("invalid indices").id),
                    transform_buffer: None,
                    first_vertex: b.first_vertex,
                    vertex_stride: b.stride,
                    first_index: Some(b.first_index),
                    transform_buffer_offset: None,
                }),
            )),
        }
    });
    let mut at = 0usize;
    let tlas_list = make_slice(tlas_list, tlas_count)
        .iter()
        .zip(make_slice(counts, tlas_count))
        .map(|(tlas, &count)| {
            let own = std::slice::from_raw_parts(instances.add(at), count);
            at += count;
            wgc::ray_tracing::TlasPackage {
                tlas_id: tlas.as_ref().expect("invalid tlas").id,
                instances: Box::new(own.iter().map(|p| {
                    Some(wgc::ray_tracing::TlasInstance {
                        blas_id: p.blas.as_ref().expect("invalid blas").id,
                        transform: &p.rows,
                        custom_data: p.id,
                        mask: p.mask as u8,
                    })
                })),
                lowest_unmodified: 0,
            }
        })
        .collect::<Vec<_>>();
    if let Err(cause) = encoder
        .context
        .command_encoder_build_acceleration_structures(encoder.id, blas_list, tlas_list.into_iter())
    {
        handle_error(
            &encoder.error_sink,
            cause,
            None,
            "wgpuCommandEncoderBuildAccelerationStructures",
        );
    }
}

/// `wgpuDeviceCreateBindGroup` with one TLAS in each binding from `first` on.
#[no_mangle]
pub unsafe extern "C" fn wgpuDeviceCreateBindGroupWithTlas(
    device: native::WGPUDevice,
    descriptor: Option<&native::WGPUBindGroupDescriptor>,
    first: u32,
    tlas_list: *const *const Tlas,
    tlas_count: usize,
) -> native::WGPUBindGroup {
    let device = device.as_ref().expect("invalid device");
    let descriptor = descriptor.expect("invalid descriptor");
    let mut entries = make_slice(descriptor.entries, descriptor.entryCount)
        .iter()
        .map(|entry| map_bind_group_entry(entry, None))
        .collect::<Vec<_>>();
    for (i, tlas) in make_slice(tlas_list, tlas_count).iter().enumerate() {
        entries.push(wgc::binding_model::BindGroupEntry {
            binding: first + i as u32,
            resource: wgc::binding_model::BindingResource::AccelerationStructure(
                tlas.as_ref().expect("invalid tlas").id,
            ),
        });
    }
    let desc = wgc::binding_model::BindGroupDescriptor {
        label: None,
        layout: descriptor.layout.as_ref().expect("invalid layout").id,
        entries: Cow::Borrowed(&entries),
    };
    let (id, error) = device
        .context
        .device_create_bind_group(device.id, &desc, None);
    if let Some(cause) = error {
        handle_error(
            &device.error_sink,
            cause,
            None,
            "wgpuDeviceCreateBindGroupWithTlas",
        );
    }
    Arc::into_raw(Arc::new(WGPUBindGroupImpl {
        context: device.context.clone(),
        id,
    }))
}
