    // A fixed local state transformation, followed by one competitive
    // update for both peripheral populations. No inter-group instruction.
    constexpr uint membrane=past+190000u,syn=past+200000u;
#ifdef MAIN_RISE
    // Bounded integral releases fit in a short. Use the existing device
    // release slab for the next volley, visible after the device barrier.
    threadgroup short oldX[832];
    device int *newX=field+past+485000u;
#else
    threadgroup int oldX[832],newX[832];
#endif
    int powerMin=0;
#if defined(LOCAL_TURN) && !defined(FREEZE_AFFERENTS)
    threadgroup float oldSlope[416];
#endif
    int arrival[2]={256,256};
#ifdef PREDICTIVE_WRITE
    // Each volley uses the previous release before any compartment is overwritten.
#ifdef BOTH_PERIPHERIES
    for(uint g=0;g<2u;g++)if(g?act:sense){
#else
    if(sense && !act){
        constexpr uint g=0;
#endif
        int matched=0,alternate=0;
        for(uint k=lane;k<100u;k+=32u){
            int current=0;
            for(uint j=0;j<832u;j++)
                current+=field[syn+832u*(100u*g+k)+j]*field[past+485000u+j];
            if(k==(g?mi:vi))matched=current;
            else alternate=max(alternate,current);
        }
        int margin=simd_sum(matched)-simd_max(alternate);
        arrival[g]=256-clamp(margin/4096,0,224);
    }
    threadgroup_barrier(mem_flags::mem_device);
#endif
#ifdef MOTOR_RESIDUAL
    // Compute a motor efference copy from the old state alone. Its
    // confidence vanishes for silent or tied terminals.
    uint predictedM=0;
    int copiedM=0;
    if(act){
        int topM=0,nextM=0;
        uint bestM=0;
        for(uint k=lane;k<100u;k+=32u){
            int scoreM=0;
            for(uint j=0;j<832u;j++)
                scoreM+=field[syn+832u*(100u+k)+j]*field[past+485000u+j];
            if(scoreM>topM){nextM=topM;topM=scoreM;bestM=k;}
            else nextM=max(nextM,scoreM);
        }
        int peakM=simd_max(topM);
        predictedM=simd_max(topM==peakM?bestM:0u);
        int rivalM=simd_max(bestM==predictedM?nextM:topM);
        copiedM=clamp((peakM-rivalM)/4096,0,256);
    }
    threadgroup_barrier(mem_flags::mem_device);
#endif
    // Simultaneous volleys share membrane decay but not write strength.
    int novelty=sense && act?(arrival[0]+arrival[1])/2:arrival[uint(act)];
#ifdef RISING_LEAK
    // Only the previous active volley is needed. This transient evolves
    // during frozen inference too; no training label or clock is read.
#ifdef MAIN_RISE
    constexpr uint riseSlot=past+490000u+2u*416u*417u+100u*416u;
#else
    constexpr uint riseSlot=past+20000u;
#endif
    int priorRise=field[riseSlot];
    int leakRise=24*max(0,novelty-(priorRise?priorRise:256))/256;
    threadgroup_barrier(mem_flags::mem_device);
    if(!lane && (sense||act))field[riseSlot]=novelty;
    threadgroup_barrier(mem_flags::mem_device);
#endif
#ifdef PREDICT_LEAK_ONLY
    // Prediction determines decay only. Both currents enter at full strength.
    arrival[0]=arrival[1]=256;
#endif
#if defined(LOCAL_POWER) && !defined(FREEZE_AFFERENTS)
    float scaledPre[26];
#endif
    for(uint i=lane;i<416u;i+=32u){
        int x=field[membrane+i],y=field[membrane+416u+i];
        int nx=x,ny=y;
#if defined(LOCAL_TURN) && !defined(FREEZE_AFFERENTS)
        uint axisE=1u-(mix32(i+0x6215u)&1u);
        float slopeE=as_type<float>(field[past+21000u+i]);
        oldSlope[i]=slopeE;
#endif
        if(sense||act){
#ifdef PAIR_INVARIANTS
            // Neighbors share only the angle key, never a peripheral projection.
            float angle=(float(mix32((i&~1u)+991u)&65535u)+.5f)*.0000479369f;
#else
            float angle=(float(mix32(i+991u)&65535u)+.5f)*.0000479369f;
#endif
#ifdef LOCAL_TURN
            angle+=as_type<float>(field[past+20000u+i]);
#endif
#ifdef MOTOR_COUNTERTURN
            // Change relative phase on a motor volley, whether evoked or autonomous.
#ifdef MATCHED_TURN
            // Relative motor rotation has the magnitude of one sensory turn.
            if(act && !sense)angle*=(lane&1u)?-.5f:.5f;
#else
            if(act && !sense && (lane&1u))angle=-angle;
#endif
#endif
            int radius=256-24*novelty/256;
#ifdef RISING_LEAK
            radius-=leakRise;
#endif
            int a=int(round(cos(angle)*radius)),c=int(round(sin(angle)*radius));
            nx=(a*x-c*y)/256; ny=(c*x+a*y)/256;
#if defined(LOCAL_TURN) && !defined(FREEZE_AFFERENTS)
            // Only the current turn's tangent, before adding either new current.
            slopeE=float(axisE?nx:-ny);
#endif
            for(uint h=0;h<2u;h++)if(h?act:sense){
                uint z=mix32(i*271u+(h?mi+100u:vi)+0x81991u);
                int dx=(int(z&127u)-64)*arrival[h];
                int dy=(int((z>>8)&127u)-64)*arrival[h];
#ifdef MOTOR_RESIDUAL
                if(h && copiedM){
                    uint expectedZ=mix32(i*271u+predictedM+100u+0x81991u);
                    dx-=(int(expectedZ&127u)-64)*copiedM;
                    dy-=(int((expectedZ>>8)&127u)-64)*copiedM;
                }
#endif
                nx+=dx/256;ny+=dy/256;
            }
        }else if(!field[484]||field[484]>2){nx/=2;ny/=2;}
#if defined(LOCAL_TURN) && !defined(FREEZE_AFFERENTS)
        if(!(sense||act) && (!field[484]||field[484]>2))slopeE*=.5f;
        if(abs(axisE?ny:nx)>=640)slopeE=0.f;
        field[past+21000u+i]=as_type<int>(slopeE);
#endif
#ifdef RADIAL_RELEASE
        // A radial branch compares local amplitudes, not absolute phase.
        // Both peers are sampled before lateral competition. All lanes
        // participate in the shuffle independently of phenotype.
        int pxR=clamp(nx,-640,640),pyR=clamp(ny,-640,640);
#ifdef PAIR_INVARIANTS
        // One complex cross product per adjacent pair. Both lanes must
        // exchange both components before selecting their own projection.
        int peerXR=simd_shuffle(pxR,ushort(lane^1u));
        int peerYR=simd_shuffle(pyR,ushort(lane^1u));
        int jointR=(lane&1u)?(pxR*peerYR-pyR*peerXR):(pxR*peerXR+pyR*peerYR);
#else
        int ampR=int(round(sqrt(float(pxR*pxR+pyR*pyR))));
#endif
        uint typeR=mix32(i+0x6215u);
#endif
        for(uint h=0;h<2u;h++){
            uint j=i+416u*h;
            int v=field[membrane+j]=clamp(h?ny:nx,-640,640);
#ifdef PAIR_INVARIANTS
            if((typeR&1u)==h)v=jointR/192;
#elif defined(RADIAL_RELEASE)
            uint offsetR=1u+(((typeR>>3)%7u)+3u*h)%7u;
            uint peerR=(lane&24u)|((lane+offsetR)&7u);
            int nearbyR=simd_shuffle(ampR,ushort(peerR));
#ifdef SPLIT_PAIR
            // Each pair retains one signed component and one local amplitude contrast.
            if((typeR&1u)==h)v=ampR-nearbyR;
#else
            if(typeR&1u)v=ampR-nearbyR;
#endif
#endif
            int u=oldX[j]=field[past+485000u+j];
#ifdef LOCAL_DECOR
            // Each compartment owns its incoming lateral contacts. Use
            // only the raw volley for inhibition, then let co-release
            // grow signed cancellation for subsequent volleys.
#ifdef LINEAR_DRIVE
            int rawD=clamp(v,-768,768);
#else
            int rawD=clamp(v*2*abs(v)/(128+abs(v)),-768,768);
#endif
#ifdef DIRECT_LOCAL
#ifdef PEER_PRODUCT
            int neighborProd=simd_shuffle(rawD,ushort(peerR));
            int outD=clamp(rawD+(rawD*neighborProd)/256,-768,768);
#else
            int outD=rawD;
#endif
#else
            uint rowD=past+20000u+j*8u;
            int sumD=0,energyD=0;
            for(uint l=0;l<8u;l++){
                int xD=simd_shuffle(rawD,ushort((lane&24u)+l));
                sumD+=field[rowD+l]*xD;
                energyD+=xD*xD;
            }
            int outD=clamp(rawD-sumD/4096,-768,768);
#endif
#ifdef SHARED_GAIN
#ifdef INSTANT_GAIN
            // Each simultaneous eight-cell patch estimates its own RMS.
            // A 128-unit floor leaves weak volleys near their original
            // scale; at 96 RMS gain is unity and at silence it is 1.25.
            int poolRms=0;
            for(uint lRes=0;lRes<8u;lRes++){
                int peerRms=simd_shuffle(outD,ushort((lane&24u)+lRes));
                poolRms+=peerRms*peerRms;
            }
            float gainRms=160.f/sqrt(16384.f+float(poolRms)*.125f);
            int releaseRes=clamp(int(round(float(outD)*gainRms)),-768,768);
#else
            // Short-lived use trace of the last actual release. This is
            // transient activity, not a learned weight. The lateral rule
            // continues to see the pre-allocation volley outD.
            uint slotRes=past+486000u+j;
            int traceRes=field[slotRes];
            traceRes=traceRes-(traceRes+7)/8+abs(u);
            field[slotRes]=traceRes;
            int budgetRes=256;
            for(uint l=0;l<8u;l++){
                int peerRes=simd_shuffle(traceRes,ushort((lane&24u)+l));
                // Opposite signed transfers truncate towards zero, so
                // the eight gains always sum to 8*256 before release.
                budgetRes+=18*(peerRes-traceRes)/(512+peerRes+traceRes);
            }
            int releaseRes=clamp(outD*budgetRes/256,-768,768);
#endif
#ifdef QUADRATIC_RELEASE
            // Eight simultaneous membrane releases share the second moment.
            // The even response has no DC component within this patch.
            int powerB=0;
            for(uint lB=0;lB<8u;lB++){
                int peerB=simd_shuffle(releaseRes,ushort((lane&24u)+lB));
                powerB+=peerB*peerB;
            }
            int meanB=powerB/8;
            int rmsB=max(32,int(round(sqrt(float(meanB)))));
            int mixedB=2*releaseRes+(releaseRes*releaseRes-meanB)/rmsB;
            // Match the original local L2 scale before the normal release cap.
            int transformedB=0;
            for(uint lB=0;lB<8u;lB++){
                int peerB=simd_shuffle(mixedB,ushort((lane&24u)+lB));
                transformedB+=peerB*peerB;
            }
            float gainB=sqrt(float(powerB)/float(max(1,transformedB)));
            releaseRes=clamp(int(round(float(mixedB)*gainB)),-768,768);
#endif
#ifdef MAIN_RISE
            newX[j]=releaseRes;
#else
            newX[j]=field[past+485000u+j]=releaseRes;
#endif
#else
            newX[j]=field[past+485000u+j]=outD;
#endif
#if !defined(FREEZE_AFFERENTS) && !defined(DIRECT_LOCAL)
            if(observed||external){
                for(uint l=0;l<8u;l++){
                    int peerD=simd_shuffle(outD,ushort((lane&24u)+l));
                    if(l==(lane&7u))continue;
                    int wD=field[rowD+l];
                    // Symmetric coactivity, normalized by local energy.
                    // No learning or decay in a silent patch.
                    int deltaD=(64*outD*peerD-wD*(energyD/256))/(32768+energyD);
                    field[rowD+l]=clamp(wD+deltaD,-1024,1024);
                }
            }
#endif
#else
            newX[j]=field[past+485000u+j]=clamp(v*2*abs(v)/(128+abs(v)),-768,768);
#endif
#ifdef LOCAL_POWER
#ifndef FREEZE_AFFERENTS
            // Use the prior energy, not the current outcome, to rescale each contact.
            uint sitePow=past+18000u+j;
            int tracePow=field[sitePow];
            float gainPow=clamp(8192.f/float(2048+tracePow/256),.25f,3.f);
            scaledPre[j/32u]=float(u)*gainPow;
            powerMin+=int(round(float(u*u)*gainPow));
            if(observed||external)field[sitePow]=tracePow-(tracePow+255)/256+u*u;
#endif
#else
            powerMin+=u*u;
#endif
        }
    }
    powerMin=max(500000,simd_sum(powerMin));
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);


    for(uint k=lane;k<100u;k+=32u){
        int v=0;
        for(uint j=0;j<832u;j++)v+=field[syn+832u*(k+100u)+j]*newX[j];
#ifdef SIGNED_COMPACT
        aux[k+100u]=v/16;
#else
        aux[k+100u]=max(0,v)/16;
#endif
#ifdef CONTENT_PROBE
        field[past+70000u+k]=v;
        field[past+70100u+k]=aux[k+100u];
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
#ifndef FREEZE_AFFERENTS
#ifdef MOTOR_PROBABILITY
    threadgroup int motorVoltage[100];
#endif
#ifdef FIT_WIDTH
    // METRIC_UPDATE
#endif
    // Only observed volleys supply a target. Evaluate before changing
    // either terminal; split any gap with the strongest positive rival.
#ifdef FIT_WIDTH
#ifdef HOLD_S
    for(uint h=0;h<1u;h++)if(false){
#else
    for(uint h=0;h<1u;h++)if(observed){
#endif
#else
    for(uint h=0;h<2u;h++)if(h?external:observed){
#endif
        uint targetMin=h?mi:vi;
#ifdef MOTOR_PROBABILITY
        if(h){
            // Compare all motor contacts on the previous release, in
            // unscaled current units. Complete the volley before any write.
            int maxLocal=-2147483647;
            for(uint k=lane;k<100u;k+=32u){
                uint rowM=syn+832u*(100u+k);
                int voltageM=0;
                for(uint j=0;j<832u;j++)voltageM+=field[rowM+j]*oldX[j];
                motorVoltage[k]=voltageM;
                maxLocal=max(maxLocal,voltageM);
            }
            int maxM=simd_max(maxLocal);
            threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
            float massM=0.f;
            for(uint k=lane;k<100u;k+=32u)
                massM+=exp(float(motorVoltage[k]-maxM)/131072.f);
            float totalM=simd_sum(massM);
            for(uint k=0;k<100u;k++){
                float shareM=exp(float(motorVoltage[k]-maxM)/131072.f)/totalM;
                float rateM=786432.f*(float(k==targetMin)-shareM)/float(powerMin);
                for(uint j=lane;j<832u;j+=32u){
                    uint siteM=syn+832u*(100u+k)+j;
                    // The original tick and contact key preserve sub-unit
                    // current in expectation without mutable random state.
                    float continuousM=rateM*float(oldX[j]);
                    int wholeM=int(continuousM);
                    float drawM=float(mix32(ev.x^siteM^0x4567a933u)>>8)*(1.f/16777216.f);
                    if(drawM<abs(continuousM-float(wholeM)))
                        wholeM+=continuousM>0.f?1:-1;
                    field[siteM]=clamp(field[siteM]+wholeM,-1536,1536);
                }
            }
            threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
            continue;
        }
#endif
        int topMin=0,otherMin=-1,ownMin=0;
        for(uint k=lane;k<100u;k+=32u){
            int v=0;
#ifdef JOINT_CORRECTION
            // Undo the /16 and /256 current scaling. Only the previous
            // competition is available, before the new spike arrives.
            if(h)v=field[past+160000u+k]*4096;
            else
#endif
            for(uint j=0;j<832u;j++)v+=field[syn+832u*(100u*h+k)+j]*oldX[j];
            if(k==targetMin)ownMin=v;
            else if(v>topMin){topMin=v;otherMin=int(k);}
        }
        int strongest=simd_max(topMin);
        int opponent=simd_max(topMin==strongest?otherMin:-1);
        int gap=clamp((1048576+strongest-simd_sum(ownMin))/(opponent<0?1:2),0,2097152);
#ifdef COMMON_ORTH
        // Suppress the common mode of the two competing terminals.
        // Project the presynaptic volley before either contact changes.
        float sharedScale=0.f;
        int usable=powerMin;
        if(opponent>=0 && gap>0){
            uint t=syn+832u*(100u*h+targetMin);
            uint r=syn+832u*(100u*h+uint(opponent));
            int dotLocal=0,normLocal=0;
            for(uint j=lane;j<832u;j+=32u){
                int common=(field[t+j]+field[r+j])/2;
                dotLocal+=oldX[j]*common;
                normLocal+=common*common;
            }
            int overlap=simd_sum(dotLocal);
            int commonPower=simd_sum(normLocal);
            sharedScale=float(overlap)/float(max(1,commonPower));
            usable=max(max(500000,powerMin/2),powerMin-int(round(float(overlap)*sharedScale)));
        }
        float eta=.75f*float(gap)/float(usable);
#else
        float eta=.75f*float(gap)/float(powerMin);
#endif
        threadgroup_barrier(mem_flags::mem_device);
        for(uint j=lane;j<832u;j+=32u){
            uint q=syn+832u*(100u*h+targetMin)+j;
#ifdef COMMON_ORTH
            float direction=float(oldX[j]);
            if(opponent>=0){
                uint rival=syn+832u*(100u*h+uint(opponent))+j;
                direction-=sharedScale*float((field[q]+field[rival])/2);
            }
            int change=int(round(eta*direction));
#elif defined(LOCAL_POWER)
            int change=int(round(eta*scaledPre[j/32u]));
#else
            int change=int(round(eta*float(oldX[j])));
#endif
#ifdef LOCAL_AGREEMENT
            // Disjoint lane-owned words store 13 two-bit signs each,
            // never previous weights. A contrary request replaces the
            // trace immediately, even when its attenuated step rounds away.
            if(change!=0)for(uint sideA=0;sideA<2u;sideA++){
                if(sideA && opponent<0)break;
                uint cellA=100u*h+(sideA?uint(opponent):targetMin);
                int requestA=sideA?-change:change;
                uint slotA=past+100000u+cellA*64u+(j/416u)*32u+lane;
                uint shiftA=2u*((j%416u)/32u);
                uint wordA=uint(field[slotA]);
                uint signA=requestA>0?1u:2u;
                uint priorA=(wordA>>shiftA)&3u;
                int stepA=priorA==signA?requestA:requestA/2;
                q=syn+832u*cellA+j;
                field[q]=clamp(field[q]+stepA,-1536,1536);
                field[slotA]=int((wordA&~(3u<<shiftA))|(signA<<shiftA));
            }
#else
#ifdef HALF_REQUEST
            change/=2;
#endif
            field[q]=clamp(field[q]+change,-1536,1536);
            if(opponent>=0){
                q=syn+832u*(100u*h+uint(opponent))+j;
                field[q]=clamp(field[q]-change,-1536,1536);
            }
#endif
        }
    }
#endif
