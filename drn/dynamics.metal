#include <metal_stdlib>
using namespace metal;
// One bit per physical site. A migration swaps exactly one occupied and one
// vacant site. No floating weights, clamping of counts, or periodic reset.
constant uint B=255u, W=0xff00u, C=0xff0000u;
constant uint E=1u<<24, P=1u<<26, O=1u<<28, A=1u<<30;
constant uint FIRE=1u<<16, REF=1u<<18, TRACE=1u<<20, SLOW=1u<<22;
constant uint READY=0x000f0000u, SPENT=0x00f00000u;
constant uint STORE=0x0f000000u, HELD=0xf0000000u;
inline uint low(uint x) {return x & (0u-x);}
inline uint move1(uint x,uint src,uint dst) {
    uint a=low(x&src), b=low(~x&dst);
    return (a && b) ? x^(a|b) : x;
}
inline uint latch(uint x,uint site,bool on) {
#ifdef HOT
    // Every audited complementary pair has exactly one occupied bit.
    return (x & ~(site*3u)) | (on ? site : site<<1);
#else
    return on ? move1(x,site<<1,site) : move1(x,site,site<<1);
#endif
}
inline uint mix32(uint x) {
    x ^= x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu;
    return x^(x>>16);
}
// Resting rebinding is distinct from activity-dependent capture.
// No first stable particle can form here. All eight sites remain reachable.
inline bool rebind(uint bonds, bool consolidate, uint random) {
    uint sample=mix32(random^0xab3483u);
    return consolidate && bonds>=3 && (sample&1023u)<bonds;
}
// Matching and binding are local to one contact. P,A are the pending
// prediction and input from the previous pulse; O is the actual local spike.
inline uint react(uint x,bool post,bool pre,bool reward,bool farEdge,
                  bool meeting,bool open,bool receptive,bool credit,bool consolidate,uint held,uint random, thread bool &paired) {
#ifdef HOT
#ifdef PACKED
    // Non-spiking, non-reward tick: observed=false. A pending false
    // prediction still ejects a particle before local chemistry. Neither
    // pairing nor reward-gated distant growth can occur on this path.
    if(!post && !reward) {
        if ((x&A) && (x&P) && receptive) x=move1(x,W,B);
        bool tag=(x&E) && !(x&P) && (random&((x&C)?127u:31u));
        uint bonds=popcount(x&C);
        if (!farEdge && !(x&A) && receptive && (x&W) && rebind(bonds,consolidate,random))
            x=move1(x,W,C);
        uint barrier=12u+popcount(x&C);
        if ((x&C) && ((random>>8)&((1u<<barrier)-1u))==0) x=move1(x,C,W);
        if ((x&W) && (random&16383u)==9u) x=move1(x,W,B);
        bool release=pre && open && ((random>>29)<popcount(x&(W|C)));
        return (x&0xffffffu) | (tag?E:E<<1) | (release?P:P<<1) |
               (O<<1) | (pre?A:A<<1);
    }
#else
    // Common quiescent case: no prediction, no preceding or new input,
    // no reward. O follows the soma; expiry, rebinding and dissociation
    // still use exactly the original random bits in the original order.
    if(!reward && !pre && !(x&(A|P))) {
        x=latch(x,O,post);
        if ((random&((x&C)?127u:31u))==0) x=latch(x,E,false);
        uint bonds=popcount(x&C);
        if (!farEdge && receptive && (x&W) && rebind(bonds,consolidate,random))
            x=move1(x,W,C);
        uint barrier=12u+popcount(x&C);
        if ((x&C) && ((random>>8)&((1u<<barrier)-1u))==0) x=move1(x,C,W);
        if ((x&W) && (random&16383u)==9u) x=move1(x,W,B);
        return x;
    }
#endif
#endif
    bool pending=x&A, predicted=x&P;
    x=latch(x,O,post);
    bool observed=x&O;
    paired = pending && observed;
    if (receptive && pending && predicted!=observed) {
        if (observed && (!farEdge || reward || (x&(W|C)))) x=move1(x,B,W);
        if (!observed) x=move1(x,W,B);
    }
    // Capture requires a previous tag at THIS contact, a persisting branch
    // plateau and a second effective release. A miss cancels the tag.
    if (predicted && observed && credit) {
        if (!reward && !farEdge && receptive && consolidate && (x&E) && held && (x&W)
            && popcount(x&(W|C))>=4 && (mix32(random)&7u)==0) {
            x=move1(x,W,C);
            x=latch(x,E,false);
        } else x=latch(x,E,true);
    }
    else if (predicted) x=latch(x,E,false);
    else if ((random&((x&C)?127u:31u))==0) x=latch(x,E,false);
    if (reward && (x&E) && (!farEdge || (x&(W|C)))) {
        // The competitor is sampled from the local free/bound population.
        if (((random>>5)&7u)<popcount(x&B)) x=move1(x,B,W);
        x=move1(x,W,C);
        x=latch(x,E,false);
    }
    if (farEdge && reward && meeting && !(x&(W|C))) {
        x=move1(x,B,C);
        paired=true;
    }
    // Local reversible adsorption. A pre-existing cluster can recapture
    // a loose particle at rest. No contact address or region is consulted.
    // Fresh mismatches still eject W; clusters can still lose particles.
    uint bonds=popcount(x&C);
    if (!farEdge && !pending && !reward && receptive && (x&W) && rebind(bonds,consolidate,random))
        x=move1(x,W,C);
    // Stronger clusters dissociate exponentially more slowly.
    uint barrier=12u+popcount(x&C);
    if ((x&C) && ((random>>8)&((1u<<barrier)-1u))==0) x=move1(x,C,W);
    if ((x&W) && (random&16383u)==9u) x=move1(x,W,B);
    uint n=popcount(x&(W|C));
    bool release=pre && open && ((random>>29)<n);
    x=latch(x,A,pre);
    return latch(x,P,release);
}

// No location, task, target identity or teaching-phase test. A release
// failing to predict a local postsynaptic event is a novelty signal.
// Coincidence at previously tagged sites enables consolidation; conflicting
// release loses a mobile bond before it can destabilize a mature cluster.
inline void remodel(thread uint &y, uint x, bool post, bool available,
                    bool inhibitory, bool credit, uint held, uint sample, thread uint &changes) {
    if(!available || inhibitory || !(x&A)) return;
    uint before=y;
    bool predicted=(x&P)!=0;
    if(post && !predicted && !(x&(W|C)) && (y&W))
        y=latch(y,E,true);
    if(post && credit && predicted && (x&E) && held && (y&W) && (sample&15u)==0u)
        y=move1(y,W,C);
    if(!post && predicted && !(x&W) && (x&C) && !held &&
       (sample&((1u<<(8u+popcount(x&C)))-1u))==0u)
        y=move1(y,C,W);
    changes+=uint((before^y)&(B|W|C) ? 1u : 0u);
}

// Bits 0..4: confidence, bit 5: one-shot credit, bit 6: pending forecast.
// Validate yesterday's dendritic forecast with independent evidence only:
// actual stimulation or sufficient opposing drive without this compartment.
// Neither the resulting spike nor the descending motor current can validate it.
constant uint TUTOR=9991056u;
inline uint observeTeacher(uint prior,bool mature,bool witness,bool spike,uint draw) {
    uint trust=prior&31u;
    bool pending=(prior&64u)!=0u;
    bool teach=pending && witness && spike && trust>=4u;
    if(pending && witness) trust=min(31u,trust+1u);
    else if(pending && trust && (draw&7u)==0u) trust--;
    else if(!pending && trust && (draw&1023u)==0u) trust--;
    return trust | (teach ? 32u : 0u) | (mature ? 64u : 0u);
}

// The source is always the OTHER compartment. A weak terminal must already
// carry a tag and fresh presynaptic activity. Only its own labile particles
// can move. No added current and no change to this tick's release draw.
inline void guide(thread uint &y,uint x,uint signal,uint held,uint draw,thread uint &changes) {
    if(!(signal&32u) || !(x&E) || !(x&W) || popcount(x&C)>=3u) return;
    // A local plateau can bridge a short lag after a tagged release.
    // Delayed capture is weaker and cannot outlast either trace.
    if(!(x&A) && (!held || (draw&96u)!=0u)) return;
    if((x&C)!=(y&C) || !(y&W) || (draw&31u)>=(signal&31u)) return;
    y=latch(move1(y,W,C),E,false);
    changes++;
}

kernel void dendrite(device const uint* meta [[buffer(0)]],
                     device const int* history [[buffer(22)]],
                     device const uint* src [[buffer(1)]],
                     device uint* syn [[buffer(2)]],
                     device uint* arbor [[buffer(3)]],
                     device const uint* soma [[buffer(4)]],
                     device int* drive [[buffer(5)]],
                     constant uint4& ev [[buffer(7)]],
#ifdef EVENTS
                     device atomic_uint* frontier [[buffer(10)]],
#endif
#ifdef PACKED
                     device const uint* previous [[buffer(11)]],
                     device uint* next [[buffer(12)]],
#endif
                     uint b [[thread_position_in_grid]]) {
#ifdef PACKED
#ifdef TILE43
    constexpr uint tile=320;
    uint lane=b%tile;
    threadgroup uint2 input[tile];
    threadgroup uint2 jobs[tile*4];
    threadgroup atomic_uint total;
    if(!lane) atomic_store_explicit(&total,0u,memory_order_relaxed);
    uint2 state=uint2(atomic_load_explicit(frontier+b,memory_order_relaxed),
                      atomic_load_explicit(frontier+400000+b,memory_order_relaxed));
    input[lane]=state;
    if(state.x) atomic_store_explicit(frontier+b,0u,memory_order_relaxed);
    uint sites=(state.x|state.y)&0x1ffffffu;
    if(ev.y && b%10==9) sites|=1u<<24;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint length=popcount(sites);
    uint offset=simd_prefix_exclusive_sum(length);
    uint size=simd_sum(length);
    uint base=0;
    if(lane%32==0) base=atomic_fetch_add_explicit(&total,size,memory_order_relaxed);
    uint begin=simd_broadcast_first(base)+offset;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count=atomic_load_explicit(&total,memory_order_relaxed);
    if(count<=tile*4) {
        uint off=begin;
        for(uint m=sites;m;m&=m-1) jobs[off++]=uint2(lane,ctz(m));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint baseID=b-lane;
        for(uint t=lane;t<count;t+=tile) {
            uint2 task=jobs[t];
            uint b=baseID+task.x,k=task.y;
            uint incoming=input[task.x].x,persistent=input[task.x].y;
            uint i=b/10, cell=soma[i], branch=arbor[b];
            bool post=cell&FIRE, reward=ev.y!=0;
            int local=post ? int(persistent>>31) : 0;
            uint seed=mix32(ev.x^b), terminal=FIRE;
            uint inhibitory=atomic_load_explicit(frontier+800000+b,memory_order_relaxed);
            uint reach=min(25u,4u*popcount(branch&W)),held=popcount(branch&HELD);
            bool receptive=branch&READY;
            uint changes=0,growth=0;
            jobs[t]=uint2(0xaa0000ffu,0);
        uint j=b+400000u*k;
#ifdef EVENTS
#ifdef HOT
        // Both layouts are sorted by site number. A new arrival at a
        // clean site never consumes a rank. PACKED retains all 25 ranks.
        uint bit=1u<<k;
        uint rank=popcount(persistent&(bit-1u));
        uint x=0xaa0000ffu;
#ifdef PACKED
        if(persistent&bit) x=previous[rank*400000+b];
#else
        if(persistent&bit) x=rank==0?first:rank==1?second:syn[j];
#endif
#else
        uint x=syn[j];
#endif
        bool farEdge=k==24 && b%10==9;
        bool isInhibitory=inhibitory&(1u<<k);
#else
        uint wire=src[j], x=syn[j];
        bool farEdge=(wire>>31)!=0;
#endif
        // An empty distant slot cannot sample its remote partner between rewards.
        if(farEdge && !(x&(W|C)) && !reward) {
#ifndef PACKED
            if (x!=0xaa0000ffu) syn[j]=latch(latch(latch(latch(x,E,false),P,false),O,false),A,false);
#endif
            continue;
        }
#ifdef EVENTS
        bool pre=incoming&(1u<<k), meeting=false;
        if(farEdge) {
            uint neighbor=soma[src[j]&0x7fffffffu];
            pre=(neighbor&terminal)!=0;
            meeting=reward && (neighbor&TRACE) && (cell&TRACE);
        }
#else
        uint peer=wire&0x7fffffffu, neighbor=soma[peer];
        bool isInhibitory=meta[peer]&16u;
        bool pre=(neighbor&terminal)!=0;
        bool meeting=reward && (neighbor&TRACE) && (cell&TRACE);
#endif
        if (farEdge && !(x&(W|C)) && !meeting) {
#ifndef PACKED
            if (x!=0xaa0000ffu) syn[j]=latch(latch(latch(latch(x,E,false),P,false),O,false),A,false);
#endif
            continue;
        }
        if (!pre && (x&0x55000000u)==0 && !(x&(W|C)) && !(farEdge && meeting)) continue;
        bool paired=false;
        bool consolidate=true;
        bool credit=local>0 && !isInhibitory;
        bool permit=receptive;
        uint y=react(x,post,pre,reward,farEdge,meeting,(farEdge ? reach>0 : k<reach),permit,credit,consolidate,held,
                     mix32(seed+0x9e3779b9u*k),paired);
        remodel(y,x,post,receptive && !farEdge && k<reach,isInhibitory,credit,held,mix32(seed^j^0xf8137u),changes);
#if !defined(NO_TEACHING) && !defined(FREEZE_AFFERENTS)
        if(post && !reward && !farEdge && receptive && !isInhibitory && k<reach && (x&E)) {
            uint source=uint(history[TUTOR+i])>>(b%10u<6u ? 8u : 0u);
            guide(y,x,source,held,mix32(seed^j^0x93d761u),changes);
        }
#endif
        // Exploratory contact on a cold local arbor. No distant sensing,
        // no prescribed partner, no minimum weight: one labile site only.
        if (!farEdge && pre && receptive && !(cell&TRACE) && !(x&(W|C))
            && !(y&(W|C)) && (mix32(seed^j^0x632ad31u)&4095u)==0) {
            y=move1(y,B,W);
            growth++;
            changes++;
        }
        // Underactive postsynaptic compartment: rare local recruitment
        // from the unbound pool near surviving clusters. A silent branch
        // without a cluster cannot use this path; mismatch remains active.
        if (!farEdge && receptive && !(cell&TRACE) && !pre && !(x&A)
            && popcount(x&C)>=3 && (x&B) && !(x&W)
            && (mix32(seed^j^0x945b21u)&8191u)==0) {
            y=move1(y,B,W);
            changes++;
        }

            changes+=uint((x&A) && ((x&P)!=0)!=post && ((x^y)&W)!=0);
            uint flags=uint(changes!=0)|(uint(paired && credit && (x&P))<<1)|(uint(paired || growth)<<2);
            jobs[t]=uint2(y,flags);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    // Local counting sort. Each branch has one writer; only immutable
    // pre-tick state is shared. No branch ID or random key changes.
    constexpr uint tile=320;
    threadgroup ushort order[tile];
    threadgroup atomic_uint bins[8];
    threadgroup uint2 input[tile];
    uint lane=b%tile;
    if(lane<8) atomic_store_explicit(&bins[lane],0u,memory_order_relaxed);
    uint arrivals=atomic_load_explicit(frontier+b,memory_order_relaxed);
    uint prev=atomic_load_explicit(frontier+400000+b,memory_order_relaxed);
    input[lane]=uint2(arrivals,prev);
    if(arrivals) atomic_store_explicit(frontier+b,0u,memory_order_relaxed);
    uint cost=popcount((arrivals|prev)&0x1ffffffu);
    uint bucket=min(cost,7u);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint pos=atomic_fetch_add_explicit(&bins[bucket],1u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint u=0;u<bucket;u++) pos+=atomic_load_explicit(&bins[u],memory_order_relaxed);
    order[pos]=ushort(lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slot=order[lane];
    uint2 state=input[slot];
    b=b-lane+slot;
#endif
#endif
    uint i=b/10, cell=soma[i], branch=arbor[b];
    bool post=cell&FIRE, reward=ev.y!=0;
    uint seed=mix32(ev.x^b);
    // The conduction delay belongs to the fixed projection, never a token.
    // REF was redundant with FIRE in v1. Let its particle return one tick
    // later and let a subset of IFG44 afferents sense this refractory tail.
    uint area=meta[i]&15u;
    bool slow=(b%10==6 && area==6 && (i/100)%3==1);
    uint terminal=slow ? REF : FIRE;
    // A shared local motor release needs more bound particles to elicit
    // a plateau than a release on an incoming association branch.
    uint burstThreshold=(area==7 && b%10<6) ? 7u : 5u;
    int excite=0, inhibit=0, burst=0;
    bool mature=false;
    uint growth=0, anchored=0, changes=0, confirmed=0;
    // Finite local induction sites limit one branch's update rate. The
    // soma cannot spend resources from a sister branch. A depleted branch
    // still transmits and still supports previously tagged reinforcement.
    uint held=popcount(branch&HELD);
    bool receptive=(branch&READY)!=0;
    uint kinetics=mix32(seed^0x78152eadu);
    // A bud extends in groups of four contact sites. The local interface
    // can still detect coincidences beyond its conducting tip.
    uint reach=min(25u,4u*popcount(branch&W));
    // Read last pulse before modifying any contact. Shunted branches
    // cannot claim a somatic spike as a successful prediction.
#ifdef EVENTS
    // Persistent chemistry (including all markers) union incoming events.
#ifdef PACKED
    uint incoming=state.x, persistent=state.y;
#else
#ifdef HOT
    // Dispatch barrier ended propagation. Only the owning branch writes now.
    uint incoming=atomic_load_explicit(frontier+b,memory_order_relaxed);
    if(incoming) atomic_store_explicit(frontier+b,0u,memory_order_relaxed);
#else
    uint incoming=atomic_exchange_explicit(frontier+b,0u,memory_order_relaxed);
#endif
    uint persistent=atomic_load_explicit(frontier+400000+b,memory_order_relaxed);
#endif
#ifdef PACKED
    int local=post ? int(persistent>>31) : 0;
    persistent&=0x1ffffffu;
#endif
    uint work=incoming|persistent;
#if defined(HOT) && !defined(PACKED)
    uint first=atomic_load_explicit(frontier+1200000+b,memory_order_relaxed);
    uint second=atomic_load_explicit(frontier+1600000+b,memory_order_relaxed);
    uint out0=0,out1=0;
#endif
    uint inhibitory=atomic_load_explicit(frontier+800000+b,memory_order_relaxed);
    if (reward && b%10==9) work|=1u<<24;
    uint nextMask=0;
#endif
#ifndef PACKED
    int local=0;
    if (post) {
#ifdef EVENTS
        for(uint scan=work;scan;scan&=scan-1u) {
            uint k=ctz(scan);
#else
        for(uint k=0;k<25;k++) {
#endif
            uint j=b+400000u*k;
#ifdef EVENTS
            if(syn[j]&P) local+=(inhibitory&(1u<<k))?-2:1;
#else
            if(syn[j]&P) local+=(meta[src[j]&0x7fffffffu]&16u)?-2:1;
#endif
        }
    }
#endif
#ifdef EVENTS
    for(uint todo=work;todo;todo&=todo-1u) {
        uint k=ctz(todo);
#else
    for(uint k=0;k<25;k++) {
#endif
#ifdef TILE43
        uint y; bool isInhibitory;
        if(count<=tile*4) {
        uint idx=begin+popcount(work&((1u<<k)-1u));
        uint2 result=jobs[idx];
        y=result.x; uint flags=result.y;
        changes+=flags&1;
        confirmed+=(flags>>1)&1;
        growth+=(flags>>2)&1;
        isInhibitory=inhibitory&(1u<<k);
        } else {
#endif
        uint j=b+400000u*k;
#ifdef EVENTS
#ifdef HOT
        // Both layouts are sorted by site number. A new arrival at a
        // clean site never consumes a rank. PACKED retains all 25 ranks.
        uint bit=1u<<k;
        uint rank=popcount(persistent&(bit-1u));
        uint x=0xaa0000ffu;
#ifdef PACKED
        if(persistent&bit) x=previous[rank*400000+b];
#else
        if(persistent&bit) x=rank==0?first:rank==1?second:syn[j];
#endif
#else
        uint x=syn[j];
#endif
        bool farEdge=k==24 && b%10==9;
#ifndef TILE43
        bool
#endif
        isInhibitory=inhibitory&(1u<<k);
#else
        uint wire=src[j], x=syn[j];
        bool farEdge=(wire>>31)!=0;
#endif
        // An empty distant slot cannot sample its remote partner between rewards.
        if(farEdge && !(x&(W|C)) && !reward) {
#ifndef PACKED
            if (x!=0xaa0000ffu) syn[j]=latch(latch(latch(latch(x,E,false),P,false),O,false),A,false);
#endif
            continue;
        }
#ifdef EVENTS
        bool pre=incoming&(1u<<k), meeting=false;
        if(farEdge) {
            uint neighbor=soma[src[j]&0x7fffffffu];
            pre=(neighbor&terminal)!=0;
            meeting=reward && (neighbor&TRACE) && (cell&TRACE);
        }
#else
        uint peer=wire&0x7fffffffu, neighbor=soma[peer];
        bool isInhibitory=meta[peer]&16u;
        bool pre=(neighbor&terminal)!=0;
        bool meeting=reward && (neighbor&TRACE) && (cell&TRACE);
#endif
        if (farEdge && !(x&(W|C)) && !meeting) {
#ifndef PACKED
            if (x!=0xaa0000ffu) syn[j]=latch(latch(latch(latch(x,E,false),P,false),O,false),A,false);
#endif
            continue;
        }
        if (!pre && (x&0x55000000u)==0 && !(x&(W|C)) && !(farEdge && meeting)) continue;
        bool paired=false;
        bool consolidate=true;
        bool credit=local>0 && !isInhibitory;
        bool permit=receptive;
#ifndef TILE43
        uint
#endif
        y=react(x,post,pre,reward,farEdge,meeting,(farEdge ? reach>0 : k<reach),permit,credit,consolidate,held,
                     mix32(seed+0x9e3779b9u*k),paired);
        remodel(y,x,post,receptive && !farEdge && k<reach,isInhibitory,credit,held,mix32(seed^j^0xf8137u),changes);
#if !defined(NO_TEACHING) && !defined(FREEZE_AFFERENTS)
        if(post && !reward && !farEdge && receptive && !isInhibitory && k<reach && (x&E)) {
            uint source=uint(history[TUTOR+i])>>(b%10u<6u ? 8u : 0u);
            guide(y,x,source,held,mix32(seed^j^0x93d761u),changes);
        }
#endif
        // Exploratory contact on a cold local arbor. No distant sensing,
        // no prescribed partner, no minimum weight: one labile site only.
        if (!farEdge && pre && receptive && !(cell&TRACE) && !(x&(W|C))
            && !(y&(W|C)) && (mix32(seed^j^0x632ad31u)&4095u)==0) {
            y=move1(y,B,W);
            growth++;
            changes++;
        }
        // Underactive postsynaptic compartment: rare local recruitment
        // from the unbound pool near surviving clusters. A silent branch
        // without a cluster cannot use this path; mismatch remains active.
        if (!farEdge && receptive && !(cell&TRACE) && !pre && !(x&A)
            && popcount(x&C)>=3 && (x&B) && !(x&W)
            && (mix32(seed^j^0x945b21u)&8191u)==0) {
            y=move1(y,B,W);
            changes++;
        }
        changes+=uint((x&A) && ((x&P)!=0)!=post && ((x^y)&W)!=0);
        confirmed+=uint(paired && credit && (x&P));
        growth+=uint(paired);
#ifdef TILE43
        }
#endif
#ifdef EVENTS
        if (y!=0xaa0000ffu) {
#ifdef PACKED
            next[popcount(nextMask)*400000+b]=y;
#elif defined(HOT)
            if(!nextMask) out0=y;
            else if(popcount(nextMask)==1) out1=y;
#endif
            nextMask|=1u<<k;
        }
#endif
#ifndef PACKED
        if (y!=x) syn[j]=y;
#endif
        anchored+=uint((y&C)!=0);
        if (y&P) {
            if (isInhibitory) inhibit++;
            else { mature=mature || popcount(y&C)>=3u; excite++; burst+=int(popcount(y&(W|C))>=burstThreshold); }
        }
    }
#ifdef EVENTS
#ifdef PACKED
    // P is set exactly on the releases counted above; store only the
    // predicate used for next tick's credit, not the facilitated drive.
    if(excite>2*inhibit) nextMask|=1u<<31;
#elif defined(HOT)
    if(out0!=first) atomic_store_explicit(frontier+1200000+b,out0,memory_order_relaxed);
    if(out1!=second) atomic_store_explicit(frontier+1600000+b,out1,memory_order_relaxed);
    if(nextMask!=persistent)
#endif
    atomic_store_explicit(frontier+400000+b,nextMask,memory_order_relaxed);
#endif
    // A successful local prediction traps one particle. New coincidences
    // replenish the plateau; local inhibition discharges it. Escape is
    // stochastic and slower for a cluster, not a timer or an input window.
    if (changes) branch=move1(branch,READY,SPENT);
    else if ((kinetics&7u)==0) branch=move1(branch,SPENT,READY);
    uint residence=(area==3 || area==4 || area==5) ? 5u : 3u;
    uint escapeMask=(1u<<(residence+min(held,2u)))-1u;
    if (inhibit>excite) branch=move1(branch,HELD,STORE);
    else if (confirmed || (excite>=2 && excite>2*inhibit)) branch=move1(branch,STORE,HELD);
    else if (((kinetics>>8)&escapeMask)==0) branch=move1(branch,HELD,STORE);
    if (growth && receptive) branch=move1(branch,B,W);
    else if (!anchored && (seed&8191u)==11u) branch=move1(branch,W,B);
    // A local after-discharge spends a trapped particle and requires a
    // resting soma. No free feedback energy and no self-refresh on silence.
    bool echo=held>=2 && !(cell&(FIRE|SLOW)) && !inhibit && !excite &&
              (branch&W) && ((kinetics>>20)&63u)==0;
    if (echo) branch=move1(branch,HELD,STORE);
    arbor[b]=branch;
    // NMDA-like local coincidence plateau; inhibitory input shunts before gain.
    int net=excite-inhibit*2;

    int facilitation=net>0 ? int(min(held,2u)) : 0;
    int plateau=(net>=2 ? 2 : 0)+facilitation;
    int gain=popcount(branch&W)>=4 ? 2 : 1;
    // Unmodulated low activity permits occasional regenerative responses
    // to real weak releases, never to a missing wire.
    bool rebound=net>0 && !burst && !(cell&TRACE) && ((kinetics>>16)&15u)==0;
    drive[b]=clamp(net*gain+plateau+(echo?5:0)+(rebound?4:0)+(net>0 ? 5*burst : 0),-8,8);
    if(mature && net>0) drive[b]+=256;
}

kernel void neuron(device const uint* meta [[buffer(0)]],
                   device uint* soma [[buffer(4)]],
                   device int* drive [[buffer(5)]],
                   device uchar* raster [[buffer(6)]],
                   device int* field [[buffer(22)]],
                   constant uint4& ev [[buffer(7)]],
                   uint i [[thread_position_in_grid]]) {
    uint m=meta[i], r=m&15u, s=soma[i], rand=mix32(ev.x+i+0x55123456u);
    uint tau=(m>>9)&15u, threshold=(m>>5)&15u;
    int current=0;
    int basal=0, distal=0;
    // Consume and clear the temporary marker. The saved drive and the
    // soma receive exactly the unmodified signed current, including on ties.
    bool nearMature=false,farMature=false;
    for(uint j=0;j<10u;j++) {
        int raw=drive[10u*i+j];
        bool marked=raw>8;
        if(marked) {raw-=256;drive[10u*i+j]=raw;}
        if(j<6u) {basal+=raw;nearMature=nearMature||marked;}
        else {distal+=raw;farMature=farMature||marked;}
    }
#ifdef NO_ARBOR_DRIVE
    // Read-only causal isolation. Receptor current, background, spike
    // competition and the random stream are untouched.
    basal=distal=0;
#endif
    // Both compartments see only released synapses. Saturating each
    // separately prevents a recurrent volley swamping an incoming volley.
    current=clamp(basal,-2,7)+clamp(distal,-2,7);
    if (basal>0 && distal>0) current+=2;
    if (distal>=5) current+=2;
#ifndef NO_FEEDBACK_INHIBITION
    // Shared, decaying spike traces recruit local shunting inhibition.
    // Only excess endogenous excitation is attenuated. No new clock,
    // population-specific set point or change to the random stream.
    threadgroup uint recent[4];
    uint count=simd_sum(uint((s&TRACE)!=0));
    if((i%100)%32==0) recent[(i%100)/32]=count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int load=int(recent[0]+recent[1]+recent[2]+recent[3]);
    // A cell that repeatedly fires on recurrent drive accumulates its
    // own slow after-current. External receptor activity is not recurrence.
    int fatigue=field[488u+i];
    if(current>0) current=max(0,current-max(0,load-2)-fatigue);
#endif
    // Descending excitation competes with the ordinary afferents. No
    // sequence, estimated length or task-dependent gate is supplied.
    if(r==7u && ev.z==255u)
        current+=field[384u+i%100u];
    // Diagnostic tap only: current before seeing this tick's observation.
    uint anticipatory=uint(clamp(current,0,63));
    // Receptors: visual, simultaneous, or isolated motor demonstration.
    bool stimulated=(ev.z%256u==i%100u) && ((r==0 && ev.z<512u) || (r==7 && ev.z>=256u));

    if ((rand%tau)==0) s=move1(s,W,B);
    if (current<=2 && (s&W)) s=move1(s,W,B);
    if (stimulated || (rand%(m>>13))==1u) current+=int(threshold)+2;
    for(int j=0;j<min(int(abs(current)),8);j++)
        s=current>0 ? move1(s,B,W) : move1(s,W,B);
    bool spike=!(s&FIRE) && popcount(s&W)>=threshold+2u*uint((s&SLOW)!=0);
    // Fast local inhibitory competition within one 100-cell minicolumn.
#ifdef HOT
    threadgroup uint activity[4];
#else
    threadgroup uint activity[100];
#endif
    uint priority=spike ? (uint(clamp(current+64,0,255))<<16)+(rand&65535u) : 0u;
#ifdef HOT
    uint candidate=(spike && stimulated ? 0x1000000u : 0u)+priority;
    uint peak=simd_max(candidate);
    if((i%100)%32==0) activity[(i%100)/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(spike && !stimulated){
        if(max(max(activity[0],activity[1]),max(activity[2],activity[3]))>priority) {
#else
    activity[i%100]=(spike && stimulated ? 0x1000000u : 0u)+priority;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (spike && !stimulated) {
        uint stronger=0;
        for(uint u=0;u<100;u++) stronger+=uint(activity[u]>priority);
        if(stronger>=1) {
#endif
            spike=false;
            for(uint j=0;j<8;j++) s=move1(s,W,B);
        }
    }
    if(spike) {
        for(uint j=0;j<8;j++) s=move1(s,W,B);
    }
#ifndef NO_FEEDBACK_INHIBITION
    field[488u+i]=min(32,max(0,fatigue-1)+int(spike && !stimulated)*12);
#endif
#ifndef FREEZE_AFFERENTS
    uint prior=uint(field[TUTOR+i]);
    // Use a conservative, no-carry counterfactual: this drive alone
    // would have to charge an empty soma despite local shunting.
    int need=int(threshold)+2*int((s&SLOW)!=0u);
#ifndef NO_FEEDBACK_INHIBITION
    need+=max(0,load-2)+fatigue;
#endif
    bool nearWitness=stimulated || (clamp(distal,-2,7)+(distal>=5 ? 2 : 0)>=need);
    bool farWitness=stimulated || (clamp(basal,-2,7)>=need);
    uint nearTrust=observeTeacher(prior,nearMature && basal>0,nearWitness,spike,mix32(rand^0x80952u));
    uint farTrust=observeTeacher(prior>>8,farMature && distal>0,farWitness,spike,mix32(rand^0x4ce13u));
    field[TUTOR+i]=int(nearTrust|(farTrust<<8));
#endif
    s=latch(s,REF,(s&FIRE)!=0);
    s=latch(s,FIRE,spike);
    s=latch(s,TRACE,spike || ((s&TRACE) && ((rand>>16)&31u)!=0));
    s=latch(s,SLOW,spike || ((s&SLOW) && ((rand>>21)&7u)!=0));
    // Unused conformations from preceding formats do not drive the cell.
    s&=0xffffffu;
    soma[i]=s;
    if(r==7) raster[ev.w*3000+i-37000]=uchar(spike)|(uchar(anticipatory)<<1);
}
