// CSR over local candidate sites, including empty buds. A distant site is
// never queued by a remote spike. Its own branch handles it on reward or
// while the contact still carries state.
kernel void propagate(device const uint* soma [[buffer(4)]],
                      device const uint* offsets [[buffer(8)]],
                      device const uint* edges [[buffer(9)]],
                      device atomic_uint* frontier [[buffer(10)]],
                      uint tid [[thread_position_in_grid]]) {
    uint i=tid/8, s=soma[i];
    if (!(s&(FIRE|REF))) return;
#ifdef HOT
    // Rows [2i,2i+1) contain FIRE; [2i+1,2i+2) contain REF.
    uint start=offsets[2*i+uint(!(s&FIRE))];
    uint stop=offsets[2*i+1+uint(bool(s&REF))];
    for(uint p=start+tid%8;p<stop;p+=8) {
#else
    for(uint p=offsets[i]+tid%8;p<offsets[i+1];p+=8) {
#endif
        uint e=edges[p];
#ifndef HOT
        if(s&((e>>31)?REF:FIRE))
#endif
            atomic_fetch_or_explicit(frontier+(e&0x7ffffu),
                1u<<((e>>19)&31u),memory_order_relaxed);
    }
}
