# Ray queries for wgpu-native

wgpu-native v29.0.1.1 lists `WGPUNativeFeature_RayQuery`, but its C API cannot build an
acceleration structure and it keeps wgpu's experimental features off. These files add both.
Without them Bloodshot builds and traces as before: `src/linux/trace/gpu/rays.h` looks for the header.
wgpu-native has its own work on this in [#630](https://github.com/gfx-rs/wgpu-native/pull/630), for wgpu 30.

```sh
git clone --depth 1 --branch v29.0.1.1 --recurse-submodules --shallow-submodules https://github.com/gfx-rs/wgpu-native
cd wgpu-native
cp "$BLOODSHOT/scripts/wgpu-ray-query/ray_query.rs" src/
patch -p1 < "$BLOODSHOT/scripts/wgpu-ray-query/ray_query.patch"
cargo build --release --locked
prefix="$HOME/.local/opt/wgpu-29"
install -Dm644 -t "$prefix/lib" target/release/libwgpu_native.so
install -Dm644 -t "$prefix/include/webgpu" ffi/webgpu-headers/webgpu.h ffi/wgpu.h "$BLOODSHOT/scripts/wgpu-ray-query/ray_query.h"
```

Then build a film as usual. `BLOODSHOT_GPU_INFO=1` says whether ray queries are on, and
`BLOODSHOT_RAY_QUERY=0` turns them off.
