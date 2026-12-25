// Reconstitute exactly the externally visible site-major array after each
// command submission. The previous published mask accounts for deletions.
kernel void materialize(device uint* syn [[buffer(2)]],
                        device atomic_uint* frontier [[buffer(10)]],
                        device const uint* packed [[buffer(12)]],
                        device uint* published [[buffer(13)]],
                        uint b [[thread_position_in_grid]]) {
    uint mask=atomic_load_explicit(frontier+400000+b,memory_order_relaxed)&0x1ffffffu;
    uint old=published[b];
    for(uint todo=old&~mask;todo;todo&=todo-1u)
        syn[b+400000u*ctz(todo)]=0xaa0000ffu;
    uint rank=0;
    for(uint todo=mask;todo;todo&=todo-1u)
        syn[b+400000u*ctz(todo)]=packed[b+400000u*rank++];
    published[b]=mask;
}
