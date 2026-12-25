#ifdef ENSEMBLE
    // One SIMD group computes the 32 competing cells of each local population.
    constexpr uint past=11225688u, bias=past+26u, peer=bias+832u;
    constexpr uint terminal=peer+832u*8u;
    threadgroup uint before[26], after[26];
    threadgroup int aux[200];
    threadgroup_barrier(mem_flags::mem_device);
    if(lane<26u) before[lane]=uint(field[past+lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint g=0;g<26u;g++) {
        uint p=groups[g], id=g*32u+lane;
        uint address=(p<32u?352u:p<64u?SLOW_ACTIVE:p<96u?INTER_ACTIVE:PERSIST_ACTIVE)+(p&31u);
        uint code=uint(field[address]);
        uint wire=mix32(id+17u);
        // Each cell samples a subset, never an exact state address.
        uint sampleMask=(wire&2047u)|1u;
        int basal=2*int(popcount((code^(wire>>11))&sampleMask))-int(popcount(sampleMask));
        // Heterogeneous dendritic integration across volleys. Quiet tails
        // expire; no position, token identity or sequence is retained.
        int charge=field[past+182000u+id];
        int decay=8+int(g%4u)*2;
        // Partially shared afferent arbors. Adjacent populations see some
        // of the same drive at different integration timescales.
        uint common=(g/2u)*32u+lane+832u;
        uint receptorWire=(lane&1u)==0u ? common : id;
        int afferent=0;
        if(sense) afferent+=int(mix32(receptorWire*257u+vi)&2047u)-1024;
        if(act) afferent+=int(mix32(receptorWire*257u+100u+mi)&2047u)-1024;
        charge=(sense||act) ? charge*decay/16+afferent : charge/2;
        field[past+182000u+id]=charge;
        int score=charge+basal*48+int(wire>>25)-field[bias+id];
        int prediction=0;
        uint bits=0;
        for(uint j=0;j<8u;j++){
            uint route=mix32(id*8u+j+177u);
            uint src=(g+1u+route%25u)%26u;
            if(j==0u)src=g^1u;
            uint bit=(before[src]>>(j==0u ? lane : route>>27))&1u;
            bits|=bit<<j;
            // Carry sub-unit updates even when an individual synapse is weak.
            prediction+=int(bit)*(field[peer+id*8u+j]/32);
        }
        // Independent basal winners, then competition with prior peer advice.
        int candidate=prediction/2;
        int confidence=field[past+183000u+id];
        prediction=confidence>64 ? candidate*min(confidence-64,512)/512 : 0;
        int raw=score*32+int(lane);
#ifdef CUT_PEER
        prediction=0;
#endif
        int guided=(score+clamp(prediction,-384,384))*32+int(lane);
        bool witness=false,win=false;
        for(uint j=0;j<6u;j++) {
            bool a=raw==simd_max(raw),b=guided==simd_max(guided);
            witness|=a;win|=b;
            if(a)raw=-10000000;
            if(b)guided=-10000000;
        }
        uint mask=simd_sum(win ? (1u<<lane):0u);
        if(!lane) after[g]=(sense||act) ? mask : before[g];
        if(!lane && !sense && !act && (!field[484] || field[484]>4))after[g]=0u;
        if(observed||external) {
#ifdef PROBE_PEER
            // Probe only: log pre-feedback prediction and independent label.
            field[past+180000u+id]=prediction;
            field[past+181000u+id]=witness ? 416 : -96;
#else
            field[bias+id]=clamp(field[bias+id]+(witness?13:-3),-512,512);
            int target=witness?416:-96;
            int merit=candidate*(2*target-candidate);
            field[past+183000u+id]=clamp(confidence-confidence/1024+merit/2048,-4096,4096);
            int err=target-candidate;
            for(uint j=0;j<8u;j++)if(bits&(1u<<j)){
                uint a=peer+id*8u+j;
                field[a]=clamp(field[a]+err/8,-6144,6144);
            }
#endif
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane<26u)field[past+lane]=int(after[lane]);
    // Equal rules for both peripheries. Old traces receive error; new
    // activity reads the old efficacy. One lane owns each target.
    for(uint k=lane;k<200u;k+=32u){
        bool teach=k<100u?observed:external;
        bool positive=k<100u?k==vi:k==100u+mi;
        int total=0,old=0;
        for(uint g=0;g<26u;g++){
            uint prior=before[g];
            if(teach) while(prior){
                uint i=ctz(prior);prior&=prior-1u;
                old+=field[terminal+(g*32u+i)*200u+k];
            }
            uint mask=after[g];
            while(mask){
                uint i=ctz(mask);mask&=mask-1u;
                total+=field[terminal+(g*32u+i)*200u+k];
            }
        }
        // Q8 efficacy, accumulate before rounding. Require consensus.
        // Feed-forward shunt subtracts expected current at the population
        // firing fraction. Learn from the residual BEFORE the outcome.
        uint pool=past+184000u+k;
        int mean=field[pool]*6/32;
        aux[k]=max(0,total-mean)/2;
#ifndef PROBE_PEER
        if(teach)for(uint g=0;g<26u;g++){
            uint mask=before[g];
            while(mask){
                uint i=ctz(mask);mask&=mask-1u;
                uint a=terminal+(g*32u+i)*200u+k;
                int w=field[a];
                int delta=((positive?32768:0)-(old-mean))/192;
                int next=clamp(w+delta,-512,512);
                field[a]=next;
                field[pool]+=next-w;
            }
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
