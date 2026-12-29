// Rope traversal of the same swept SAH as the reference. Depth-first
// successors allow divergent rays to descend without private stacks.
fn traverse(r:Ray,t:f32,mask:u32,start:f32,end:f32)->Hit {
    var h=Hit(end,vec2f(0),none,none);
    let inv=inverseDirection(r.d);
    var i=cam.top;
    while (i!=none) {
        let a=nodeAt(i);
        if(!overlaps(a,r.o,inv,h.t)) {i=a.escape; continue;}
        if(a.list==none) {i++;continue;}
        i=a.escape;
        let n=indexAt(a.list);
        for(var j=1u;j<=n;j++) {
            let id=indexAt(a.list+j);
            if((objects[id].mask&mask)==0u) {continue;}
            let delta=closeOffset(objects[id].span);
            let m=pose(id,t);
            let o=(r.o-m.origin)*m.dual;
            let d=r.d*m.dual;
            let invD=inverseDirection(d);
            let ad=abs(d);
            let kz=select(select(2u,1u,ad.y>=ad.z),0u,ad.x>=ad.y && ad.x>=ad.z);
            var kx=select(kz+1u,0u,kz==2u);
            var ky=select(kx+1u,0u,kx==2u);
            let dz=d[kz];
            if(dz==0.) {continue;}
            if(dz<0.) {let tmp=kx;kx=ky;ky=tmp;}
            let sz=1./dz;let sx=d[kx]*sz;let sy=d[ky]*sz;
            var k=objects[id].mesh;
            while(k!=none) {
                let b=nodeAt(k);
                if(!overlaps(b,o,invD,h.t)) {k=b.escape;continue;}
                if(b.list==none) {k++;continue;}
                k=b.escape;
                let count=indexAt(b.list);
                for(var u=0u;u<count;u++) {
                    let ix=b.list+4u*u+1u;
                    let v0=position(indexAt(ix),delta,t);
                    let v1=position(indexAt(ix+1u),delta,t);
                    let v2=position(indexAt(ix+2u),delta,t);
                    let va=v0-o;let vb=v1-o;let vc=v2-o;
                    let pa=vec2f(va[kx]-sx*va[kz],va[ky]-sy*va[kz]);
                    let pb=vec2f(vb[kx]-sx*vb[kz],vb[ky]-sy*vb[kz]);
                    let pc=vec2f(vc[kx]-sx*vc[kz],vc[ky]-sy*vc[kz]);
                    let u0=wtEdge(pc,pb);
                    let u1=wtEdge(pa,pc);
                    let u2=wtEdge(pb,pa);
                    if((u0<0. || u1<0. || u2<0.) && (u0>0. || u1>0. || u2>0.)) {continue;}
                    let det=u0+u1+u2;
                    if(det==0.) {continue;}
                    let tw=(u0*(sz*va[kz])+u1*(sz*vb[kz])+u2*(sz*vc[kz]))/det;
                    let dist=triPlaneT(d,v0,v1,v2,va,vb,vc,tw);
                    if(!(dist>start && dist<=h.t)) {continue;}
                    if(dist==h.t && (id>h.id || (id==h.id && indexAt(ix+3u)>=indexAt(h.index+3u)))) {continue;}
                    h=Hit(dist,vec2f(u1/det,u2/det),id,ix);
                    if(mask==2u) {return h;}
                }
            }
        }
    }
    return h;
}
fn intersect(r:Ray,t:f32,mask:u32,end:f32)->Hit {
    return traverse(r,t,mask,0.,end);
}
