#ifdef DEVELOP
    // Paired dendritic excitation/inhibition. No external clock or
    // individually addressed delay elements. Both compartments integrate
    // the actual ongoing volley, with heterogeneous local feedback.
    constexpr uint membrane=past+190000u, syn=past+200000u;
    constexpr uint stats=past+370000u, gain=past+380000u;
    threadgroup int oldX[832], newX[832];
    threadgroup int normsTotal[2];
    threadgroup_barrier(mem_flags::mem_device);
    int normsLocal[2]={0,0};
    for(uint b=0;b<13u;b++){
        uint i=b*32u+lane;
        uint seed=mix32(i+991u);
        int x=field[membrane+i], y=field[membrane+416u+i];
        oldX[i]=x;oldX[416u+i]=y;

        int nx=x,ny=y;
        if(sense||act) {
            float theta=(float(seed&65535u)+0.5f)*0.0000479369f;
            int a=int(round(cos(theta)*232)),c=int(round(sin(theta)*232));
            nx=(a*x-c*y)/256;ny=(c*x+a*y)/256;
            for(uint h=0;h<2;h++)if(h?act:sense){
                uint r=h?mi+100u:vi;
                uint j=gain+i*200u+r;
                uint z=mix32(i*271u+r+0x81991u);
                int v=int(z&127u)-64, w=int((z>>8)&127u)-64;
                int d=field[j];
                // Estimate pre-contact background per synapse. Learn a
                // bounded feedforward shunt rather than storing the summed
                // postsynaptic response back into its recurrent input.
                int level=d&255;
                int fatigue=d>>8;
                int drive=256-clamp(fatigue/128,0,176);
                nx+=v*drive/256;
                ny+=w*drive/256;
#if !defined(PROBE_PEER) && !defined(STATIC_INPUT)
                if(h?external:observed) {
                    int use=abs(v)+abs(w);
                    int localRate=field[past+371000u+r];
                    int expected=max(0,localRate-360)*use/16;
                    int next=clamp(fatigue+(expected-fatigue)/8,0,24576);
                    field[j]=(next<<8)|min(255,level+1);
                }
#endif
            }
        } else if(!field[484]||field[484]>2) {nx=x/2; ny=y/2;}
        newX[i]=field[membrane+i]=clamp(nx,-640,640);
        newX[416u+i]=field[membrane+416u+i]=clamp(ny,-640,640);
    }
    // Local lateral inhibition is learned from coactivation, with
    // disjoint sources for the two populations. Update only after the
    // eligibility state is read; slow decorrelation is not a lookup.
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef STATIC_INPUT
    int curr[26];
    for(uint b=0;b<26u;b++) {
        uint i=32u*b+lane;
        int inhibition=0;
        for(uint l=0;l<16u;l++) {
            #ifdef COLONY
            uint j=b*32u+3u*l+lane%3u;
            if(j>=(b+1u)*32u)continue;
#else
            uint j=b*32u+2u*l+(lane&1u);
#endif
            int a=field[past+470000u+i*16u+l];
            inhibition+=a*newX[j];
        }
        curr[b]=clamp(newX[i]-inhibition/1024,-768,768);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint b=0;b<26u;b++) {
        uint i=32u*b+lane;
        oldX[i]=field[past+485000u+i];
        newX[i]=field[past+485000u+i]=curr[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef PROBE_PEER
    if(observed||external)for(uint b=0;b<26u;b++){
        uint i=b*32u+lane;
        for(uint l=0;l<16u;l++){
            #ifdef COLONY
            uint j=b*32u+3u*l+lane%3u;
            if(j>=(b+1u)*32u)continue;
#else
            uint j=b*32u+2u*l+(lane&1u);
#endif
            if(i==j)continue;
            uint a=past+470000u+i*16u+l;
            int w=field[a];
            field[a]=clamp(w-w/64+newX[i]*newX[j]/4096,-96,96);
        }
    }
#endif
#endif
    normsLocal[0]=0;normsLocal[1]=0;
    for(uint b=0;b<26u;b++){
        int x=oldX[b*32u+lane];
        normsLocal[lane&1u]+=x*x;
    }
    for(uint h=0;h<2;h++){
        int sum=simd_sum(normsLocal[h]);
        if(!lane)normsTotal[h]=max(500000,sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup_barrier(mem_flags::mem_device);
#if !defined(PROBE_PEER) && !defined(STATIC_INPUT)
    if(observed||external)for(uint k=lane;k<200u;k+=32u){
        int r=field[past+371000u+k];
        bool hit=(observed&&k==vi)||(external&&k==100u+mi);
        field[past+371000u+k]=r-(r+255)/256+32*int(hit);
    }
#endif
#ifdef COLONY
// COLONY_INCLUDE
#else
    threadgroup int verified[2];
#ifdef APPRENTICE
    // Only previous charge and prior reliability are available to the
    // apical instructor. Actual drive affects eligibility on later ticks.
    threadgroup int priorVote[200], advisor[2];
#endif
    if(lane<2u)verified[lane]=0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int slowError[7],fastError[7];
    for(uint k=lane;k<200u;k+=32u){
        bool teach=k<100u?observed:external;
        if(!teach && k<100u)continue;
        uint off=syn+832u*k;
        int pre[2]={0,0},post[2]={0,0};
        for(uint j=0;j<832u;j++){
            int w=field[off+j];
            pre[j&1u]+=w*oldX[j];post[j&1u]+=w*newX[j];
        }
        // The slow population can be examined alone without altering
        // its state. The fast population has no direct teaching target
        // except the same peripheral event as the slow one.
        int excitation=post[1];
#ifndef CUT_FAST
        excitation=(excitation+post[0])/2;
#endif
#ifndef ISOLATE_TRAIN
#ifdef SOLO
        aux[k]=max(0,excitation)/16;
#else
        // Graded release before the common peripheral competition.
        aux[k]+=max(0,excitation)/16;
#endif
#endif
#ifndef PROBE_PEER
        if(teach) {
            bool hit=k<100u?k==vi:k==100u+mi;
            int target=hit?1048576:0;
            int fast=pre[0]/1024;
            int trust=field[stats+k];
#ifdef APPRENTICE
#ifdef ALWAYS_ADVISE
            priorVote[k]=fast;
#else
            priorVote[k]=trust>=128 ? fast : 0;
#endif
#endif
            // Modulate reliable contrast (including suppression), only if
            // the teacher was predictive before the sensory outcome.
            int baseline=field[stats+800u+k]/128;
            int benefit=abs(target/1024-baseline)-abs(target/1024-fast);
            field[stats+800u+k]+=target/1024-baseline;
            // A confirmed signal recruits lateral inhibition: sibling
            // errors must also be corrected, otherwise frequent winners
            // selectively amplify themselves.
            bool eligible=trust>=128 && benefit>128;
            if(hit || abs(fast)>256){
                field[stats+k]=clamp(trust-trust/32+benefit/4,-2048,2048);
            }
            field[stats+400u+k]++;

            if(eligible && hit)verified[k/100u]=1;
            if(eligible)field[stats+600u+k]++;
            fastError[k/32u]=clamp(target-pre[0],-2097152,2097152);
            slowError[k/32u]=clamp(target-pre[1],-2097152,2097152);
        }
#endif
    }
#ifndef PROBE_PEER
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef APPRENTICE
    // Lateral competition and abstention on low margins.
    for(uint h=0;h<2u;h++)if(h?external:observed){
        int peakVote=0;
        for(uint u=lane;u<100u;u+=32u)peakVote=max(peakVote,priorVote[100u*h+u]);
        peakVote=simd_max(peakVote);
        int who=-1,countHigh=0;
        for(uint u=lane;u<100u;u+=32u){
            int support=priorVote[100u*h+u];
            countHigh+=int(support>peakVote-96);
            if(support==peakVote)who=int(u);
        }
        countHigh=simd_sum(countHigh);
        who=simd_max(who);
        if(lane==0){
#ifdef ALWAYS_ADVISE
            advisor[h]=who;
#else
            advisor[h]=(peakVote>=384 && countHigh==1)?who:-1;
#endif
            if(advisor[h]>=0){
                field[stats+1500u+h]++;
                field[stats+1502u+h]+=int(uint(who)==(h?mi:vi));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    for(uint k=lane;k<200u;k+=32u){
        if(k<100u?observed:external){
            uint off=syn+832u*k;
            int rate=6;
#ifdef UNIFORM
            rate=4;
#endif
            uint channel=k/100u;
            int reliable=verified[channel];
#ifdef SCRAMBLE
            reliable=field[stats+1400u+channel];
#endif
#if !defined(NO_LESSON) && !defined(UNIFORM) && !defined(APPRENTICE)
            // Confirmed familiar volleys need less write current: spare
            // the pre-existing circuit and devote resources to surprises.
            if(reliable){
                rate=2;
                field[stats+200u+k]++;
            }
#endif
            int df=fastError[k/32u],ds=slowError[k/32u];
#ifdef APPRENTICE
            // A recipient sometimes cannot capture the peripheral error.
            // Its membrane still sees identical stimuli in all conditions.
            bool capture=(mix32(ev.x^0x5b814021u)&7u)==0u;
#ifdef PEER_ONLY
            capture=false;
#endif
            if(k%100u==0u && capture)field[stats+1504u+channel]++;
            if(!capture){
                int instructor=advisor[channel];
#ifdef SCRAMBLE
                if(instructor>=0)instructor=(instructor+1+int(mix32(ev.x)%99u))%100;
#endif
#ifdef NO_LESSON
                instructor=-1;
#endif
                if(instructor<0)rate=0;
                else {
                    // No target, posterior spikes or validation bit here.
                    int priorStudent=0;
                    for(uint m=1u;m<832u;m+=2u)
                        priorStudent+=field[off+m]*oldX[m];
                    ds=clamp((int(k%100u)==instructor?1048576:0)-priorStudent,-2097152,2097152);
                    rate=4;
                    field[stats+200u+k]++;
                }
            }
#endif
            for(uint j=0;j<832u;j++){
                int err=(j&1u)?ds:df;
                int step=(j&1u)?rate:6;
                int delta=int(round(float(err)*float(oldX[j])*float(step)/(8.f*float(normsTotal[j&1u]))));
                field[off+j]=clamp(field[off+j]+delta,-1536,1536);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if(lane<2u && (lane?external:observed))field[stats+1400u+lane]=verified[lane];
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#endif
