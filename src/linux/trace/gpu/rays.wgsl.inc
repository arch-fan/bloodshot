// The ray-tracing units of the card find the hit. `steps` is 0 when nothing
// moves by itself during the shutter. Otherwise there is one TLAS for each step,
// with everything where it is at that moment, and path() draws one of them.
@group(0) @binding(16) var tlas0:acceleration_structure;
@group(0) @binding(17) var tlas1:acceleration_structure;
@group(0) @binding(18) var tlas2:acceleration_structure;
@group(0) @binding(19) var tlas3:acceleration_structure;
@group(0) @binding(20) var tlas4:acceleration_structure;
@group(0) @binding(21) var tlas5:acceleration_structure;
@group(0) @binding(22) var tlas6:acceleration_structure;
@group(0) @binding(23) var tlas7:acceleration_structure;
// The units give a rounded distance. A ray that leaves a long thin triangle can
// find it again: ask the plane, as the rope traversal does.
fn planeT(r:Ray,t:f32,h:Hit)->f32 {
    let m=pose(h.id,t);
    let delta=closeOffset(objects[h.id].span);
    let o=(r.o-m.origin)*m.dual;
    let v0=position(indexAt(h.index),delta,t);
    let v1=position(indexAt(h.index+1u),delta,t);
    let v2=position(indexAt(h.index+2u),delta,t);
    return triPlaneT(r.d*m.dual,v0,v1,v2,v0-o,v1-o,v2-o,h.t);
}
fn traverse(r:Ray,t:f32,mask:u32,start:f32,end:f32)->Hit {
    let miss=Hit(end,vec2f(0),none,none);
    let size=dot(r.d,r.d);
    if(!(size>0. && size<1.e30 && end>start && peak(abs(r.o))<1.e30)) {return miss;}
    let near=start+.01*(1.+peak(abs(r.o)))/sqrt(size);
    var low=start;
    for(var again=0u;again<8u && low<end;again++) {
        // Any hit is enough for a shadow. All the triangles are opaque.
        let ask=RayDesc(select(1u,5u,mask==2u),mask&255u,low,end,r.o,r.d);
        var q:ray_query;
        switch(select(0u,u32(t*steps),steps>0.)) {
            case 1u: {rayQueryInitialize(&q,tlas1,ask);}
            case 2u: {rayQueryInitialize(&q,tlas2,ask);}
            case 3u: {rayQueryInitialize(&q,tlas3,ask);}
            case 4u: {rayQueryInitialize(&q,tlas4,ask);}
            case 5u: {rayQueryInitialize(&q,tlas5,ask);}
            case 6u: {rayQueryInitialize(&q,tlas6,ask);}
            case 7u: {rayQueryInitialize(&q,tlas7,ask);}
            default: {rayQueryInitialize(&q,tlas0,ask);}
        }
        while(rayQueryProceed(&q)) {}
        let c=rayQueryGetCommittedIntersection(&q);
        if(c.kind==0u) {return miss;}
        let h=Hit(c.t,c.barycentrics,c.instance_custom_data,objects[c.instance_custom_data].mesh+4u*c.primitive_index);
        if(h.t>near || planeT(r,t,h)>start) {return h;}
        low=bitcast<f32>(bitcast<u32>(h.t)+8u);
    }
    return miss;
}
fn intersect(r:Ray,t:f32,mask:u32,end:f32)->Hit {
    return traverse(r,t,mask,0.,end);
}
