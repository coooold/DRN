// Metal runtime. Python owns no pointers into live command buffers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
struct GPU {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> dend, soma, associate;
    id<MTLBuffer> buf[17], offsets, edges, frontier;
    id<MTLComputePipelineState> propagate;
    id<MTLComputePipelineState> unpack;
    id<MTLBuffer> ranks[2], published;
    unsigned side=0;
    bool prepared=false, hot=false;
};
static thread_local char msg[4096];
static int fail(NSString *s) {
    snprintf(msg,sizeof msg,"%s",s.UTF8String);
    return -1;
}
extern "C" const char *reason(){return msg;}
extern "C" void destroy(GPU *g){delete g;}
extern "C" GPU *create(const char *src, size_t *sizes) {
    @autoreleasepool {
        GPU *g = new GPU();
        g->hot=strncmp(src,"#define HOT 1",13)==0;
        g->device=MTLCreateSystemDefaultDevice();
        if (!g->device) { fail(@"Metal unavailable"); delete g; return nullptr; }
        NSError *err=nil;
        id<MTLLibrary> lib=[g->device newLibraryWithSource:[NSString stringWithUTF8String:src]
                            options:nil error:&err];
        if(!lib){fail(err.description); delete g;return nullptr;}
        for (int i=0;i<2;i++) {
            auto f=[lib newFunctionWithName:i?@"neuron":@"dendrite"];
            auto p=[g->device newComputePipelineStateWithFunction:f error:&err];
            if(!p){fail(err.description);delete g;return nullptr;}
            if(i && g->hot && p.threadExecutionWidth!=32){
                fail(@"DRN-4.1 requires 32-wide SIMD groups");delete g;return nullptr;
            }
            if(i) g->soma=p; else g->dend=p;
        }
        auto assoc=[lib newFunctionWithName:@"associate"];
        if(!assoc) {fail(@"missing associative kernel");delete g;return nullptr;}
        g->associate=[g->device newComputePipelineStateWithFunction:assoc error:&err];
        if(!g->associate || g->associate.threadExecutionWidth!=32) {
            fail(@"Associative projection requires a 32-wide SIMD group");delete g;return nullptr;
        }
        if ([lib.functionNames containsObject:@"propagate"]) {
            g->propagate=[g->device newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"propagate"] error:&err];
            if(!g->propagate){fail(err.description);delete g;return nullptr;}
            g->offsets=[g->device newBufferWithLength:80001*4 options:MTLResourceStorageModeShared];
            g->edges=[g->device newBufferWithLength:10000000*4 options:MTLResourceStorageModeShared];
            g->frontier=[g->device newBufferWithLength:2000000*4 options:MTLResourceStorageModeShared];
            if(!g->offsets||!g->edges||!g->frontier){fail(@"CSR allocation failed");delete g;return nullptr;}
        }
        if ([lib.functionNames containsObject:@"materialize"]) {
            g->unpack=[g->device newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"materialize"] error:&err];
            if(!g->unpack){fail(err.description);delete g;return nullptr;}
            if(g->dend.maxTotalThreadsPerThreadgroup<320){
                fail(@"DRN-4.2 requires 320 threads per tile");delete g;return nullptr;
            }
            for(int i=0;i<2;i++) g->ranks[i]=[g->device newBufferWithLength:10000000*4 options:MTLResourceStorageModeShared];
            g->published=[g->device newBufferWithLength:400000*4 options:MTLResourceStorageModeShared];
            if(!g->ranks[0]||!g->ranks[1]||!g->published){fail(@"packed allocation failed");delete g;return nullptr;}
        }
        g->queue=[g->device newCommandQueue];
        for(int i=0;i<17;i++){
            g->buf[i]=[g->device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared];
            if(!g->buf[i]) {fail(@"Buffer allocation failed"); delete g;return nullptr;}
        }
        return g;
    }
}
extern "C" void *memory(GPU *g,int i){return g->buf[i].contents;}
extern "C" const char *device(GPU *g){return g->device.name.UTF8String;}
// Derived caches only; rebuild from the canonical snapshot on first use.
static void prepare(GPU *g) {
    auto meta=(const unsigned*)g->buf[0].contents;
    auto src=(const unsigned*)g->buf[1].contents;
    auto syn=(const unsigned*)g->buf[2].contents;
    auto off=(unsigned*)g->offsets.contents;
    auto edge=(unsigned*)g->edges.contents;
    auto mask=(unsigned*)g->frontier.contents;
    auto packed=(unsigned*)g->ranks[0].contents;
    auto published=(unsigned*)g->published.contents;
    // The second rank plane is scratch until the first dendrite dispatch.
    auto net=(int*)g->ranks[1].contents;
    if(net) memset(net,0,400000*sizeof(int));
    memset(off,0,80001*4);
    memset(mask,0,2000000*4);
    for(unsigned j=0;j<10000000;j++){
        if(meta[src[j]&0x7fffffffu]&16u) mask[800000+j%400000]|=1u<<(j/400000);
        if(src[j]<40000) {
            unsigned b=j%400000;
            bool slow=b%10==6 && (meta[b/10]&15)==6 && b/1000%3==1;
            off[(g->hot?2*src[j]+slow:src[j])+1]++;
        }
        if(syn[j]!=0xaa0000ffu) {
            unsigned b=j%400000, rank=__builtin_popcount(mask[400000+b]);
            if(packed) {
                packed[rank*400000+b]=syn[j];
                if(syn[j]&(1u<<26)) net[b]+=(meta[src[j]&0x7fffffffu]&16u)?-2:1;
            }
            if(!packed && rank<2) mask[1200000+rank*400000+b]=syn[j];
            mask[400000+b]|=1u<<(j/400000);
        }
    }
    for(unsigned i=1;i<=80000;i++) off[i]+=off[i-1];
    unsigned cursor[80000];
    memcpy(cursor,off,sizeof cursor);
    for(unsigned j=0;j<10000000;j++) if(src[j]<40000){
        unsigned b=j%400000;
        bool slow=b%10==6 && (meta[b/10]&15)==6 && b/1000%3==1;
        edge[cursor[g->hot?2*src[j]+slow:src[j]]++]=b|((j/400000)<<19)|(unsigned(slow)<<31);
    }
    // Only the sign of the previous shunt enters credit. Encode it above
    // the 25 physical bits, including when resuming an arbitrary snapshot.
    if(packed) for(unsigned b=0;b<400000;b++){
        published[b]=mask[400000+b];
        if(net[b]>0) mask[400000+b]|=1u<<31;
    }
    g->prepared=true;
}
static void bindMemory(GPU *g,id<MTLComputeCommandEncoder> enc) {
    for(int i=0;i<7;i++) [enc setBuffer:g->buf[i] offset:0 atIndex:i];
    for(int i=7;i<17;i++) [enc setBuffer:g->buf[i] offset:0 atIndex:i+7];
}
// Exactly one group: updates are ordered after all somatic spikes.
static void associate(GPU *g,id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:g->associate];
    [enc dispatchThreads:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
static void bindRanks(GPU *g,id<MTLComputeCommandEncoder> enc){
    [enc setBuffer:g->ranks[g->side] offset:0 atIndex:11];
    g->side^=1;
    [enc setBuffer:g->ranks[g->side] offset:0 atIndex:12];
}
static void publish(GPU *g,id<MTLComputeCommandEncoder> enc){
    [enc setBuffer:g->published offset:0 atIndex:13];
    [enc setComputePipelineState:g->unpack];
    [enc dispatchThreads:MTLSizeMake(400000,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
extern "C" int advance(GPU *g, const unsigned *events, int count){
    @autoreleasepool {
        id<MTLCommandBuffer> cb=[g->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        bindMemory(g,enc);
        if(g->propagate){
            if(!g->prepared) prepare(g);
            [enc setBuffer:g->offsets offset:0 atIndex:8];
            [enc setBuffer:g->edges offset:0 atIndex:9];
            [enc setBuffer:g->frontier offset:0 atIndex:10];
        }
        for(int t=0;t<count;t++){
            [enc setBytes:events+t*4 length:16 atIndex:7];
            if(g->propagate){
                [enc setComputePipelineState:g->propagate];
                [enc dispatchThreads:MTLSizeMake(320000,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if(g->unpack) bindRanks(g,enc);
            for(int s=0;s<2;s++){
                auto p=s?g->soma:g->dend;
                [enc setComputePipelineState:p];
                [enc dispatchThreads:MTLSizeMake(s?40000:400000,1,1)
                  threadsPerThreadgroup:MTLSizeMake(s?100:(g->unpack?320:128),1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            associate(g,enc);
        }
        if(g->unpack) publish(g,enc);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)return fail(cb.error.description);
        return 0;
    }
}

// Diagnostic only: real ordered ticks on a disposable network. Separate
// command buffers permit per-kernel timestamps, including dispatch costs.
extern "C" int profile(GPU *g,const unsigned *events,int count,double *us){
    if(!g->propagate) return fail(@"requires events");
    if(!g->prepared) prepare(g);
    for(int t=0;t<count;t++) @autoreleasepool {
        for(int k=0;k<3;k++) {
            id<MTLCommandBuffer> cb=[g->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            bindMemory(g,enc);
            [enc setBuffer:g->offsets offset:0 atIndex:8];
            [enc setBuffer:g->edges offset:0 atIndex:9];
            [enc setBuffer:g->frontier offset:0 atIndex:10];
            [enc setBytes:events+t*4 length:16 atIndex:7];
            if(g->unpack && k==1) bindRanks(g,enc);
            [enc setComputePipelineState:k==0?g->propagate:k==1?g->dend:g->soma];
            [enc dispatchThreads:MTLSizeMake(k==0?320000:k==1?400000:40000,1,1)
                threadsPerThreadgroup:MTLSizeMake(k==2?100:(k==1&&g->unpack?320:128),1,1)];
            if(k==2) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                associate(g,enc);
            }
            if(g->unpack && k==2 && t==count-1) {
                [enc setBuffer:g->ranks[g->side] offset:0 atIndex:12];
                publish(g,enc);
            }
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted) return fail(cb.error.description);
            us[3*t+k]=(cb.GPUEndTime-cb.GPUStartTime)*1e6;
        }
    }
    return 0;
}
