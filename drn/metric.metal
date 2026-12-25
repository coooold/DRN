    // Motor learning only: P starts at I, x is the preceding normalized volley.
    // Each lateral pair changes by -(Px)_i (Px)_j / (0.2 + x'Px).
    // Disposable 1/5 FP32 offsets from I: first rows [72000,188000) + [380000,437472),
    // second rows [490000,663472) in the temporary field extension;
    // packed motor rounding errors occupy [440000,481600), relative to past.
#if defined(LOCAL_AGREEMENT) || defined(JOINT_CORRECTION) || defined(MOTOR_PROBABILITY)
#error Incompatible compact update or overlapping field storage
#endif
    // Symmetric lateral couplings stored as 2x2 tiles, initialized to I
    // via a zero offset. The two halves of a tile share a lane owner.
#ifdef MAIN_RISE
    constexpr uint tailStart=past+490000u+2u*416u*417u;
#else
    constexpr uint tailStart=past+440000u;
#endif
    threadgroup float2 filtF[416];
#ifdef MAIN_RISE
    // Do not cache a second 16 KiB vector. Read from immutable oldX.
#define PRE_F(i) (float2(oldX[2*(i)],oldX[2*(i)+1])*unitF)
#else
    threadgroup float2 preF[416];
#define PRE_F(i) preF[i]
#endif
    if(external){
        float unitF=rsqrt(float(powerMin));
#ifndef MAIN_RISE
        for(uint r=lane;r<416u;r+=32u)
            preF[r]=float2(oldX[2*r],oldX[2*r+1])*unitF;
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        float workF=0.f;
        for(uint r=lane;r<416u;r+=32u){
            float2 v=PRE_F(r);
            uint startF=(r/FIT_WIDTH)*FIT_WIDTH;
            for(uint s=startF;s<startF+FIT_WIDTH;s++){
                uint m=max(r,s),j=min(r,s);
                uint addr=m*(m+1u)+2u*j;
#ifdef MAIN_RISE
                uint slot=past+490000u+addr,second=slot+416u*417u;
#else
                uint slot=past+(addr<116000u?72000u+addr:264000u+addr);
                uint second=past+490000u+addr;
#endif
                float2 u0=as_type<float2>(int2(field[slot],field[slot+1]));
                float2 u1=as_type<float2>(int2(field[second],field[second+1]));
                float2 a=PRE_F(s);
                v+=r>=s?float2(dot(u0,a),dot(u1,a)):a.x*u0+a.y*u1;
            }
            filtF[r]=v;
            workF+=dot(v,PRE_F(r));
        }
        float factorF=1.f/(0.2f+max(0.f,simd_sum(workF)));
        threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
#ifndef HOLD_P
        for(uint r=lane;r<416u;r+=32u){
            for(uint s=(r/FIT_WIDTH)*FIT_WIDTH;s<=r;s++){
                uint addr=r*(r+1u)+2u*s;
#ifdef MAIN_RISE
                uint slot=past+490000u+addr,second=slot+416u*417u;
#else
                uint slot=past+(addr<116000u?72000u+addr:264000u+addr);
                uint second=past+490000u+addr;
#endif
                float2 u0=as_type<float2>(int2(field[slot],field[slot+1]))-filtF[r].x*filtF[s]*factorF;
                float2 u1=as_type<float2>(int2(field[second],field[second+1]))-filtF[r].y*filtF[s]*factorF;
                if(r==s)u1.x=u0.y;
                field[slot]=as_type<int>(u0.x);field[slot+1]=as_type<int>(u0.y);
                field[second]=as_type<int>(u1.x);field[second+1]=as_type<int>(u1.y);
            }
        }
#endif
#if defined(METRIC_LMS) || defined(LOCAL_CURRENTS)
        // Each terminal owns a disjoint row. Its prediction uses the old
        // weights for this row, independent of updates to the others.
        for(uint k=0;k<100u;k++){
            uint baseF=syn+832u*(100u+k),tailF=tailStart+416u*k;
            float prediction=0.f;
            for(uint r=lane;r<416u;r+=32u){
                float2 w=float2(field[baseF+2*r],field[baseF+2*r+1]);
                w+=float2(as_type<short2>(field[tailF+r]))/4096.f;
                prediction+=dot(w,PRE_F(r));
            }
#ifdef LOCAL_CURRENTS
            float currentF=simd_sum(prediction);
            if(k!=mi && currentF<=0.f)continue;
            float requestF=k==mi?1048576.f*unitF-currentF:-currentF;
            float stepF=clamp(requestF,-2097152.f*unitF,2097152.f*unitF)*factorF;
            if(k==mi)stepF=max(0.f,stepF);
#ifdef MOTOR_STEP
            stepF*=1.5f;
#endif
#else
            float stepF=((k==mi?512.f:0.f)-simd_sum(prediction))*factorF;
#endif
#else
        // Vote with the complete pre-update weights and Q12 fractions.
        float ownF=0.f,peakF=0.f;
        int otherF=-1;
        for(uint k=0;k<100u;k++){
            uint baseF=syn+832u*(100u+k),tailF=tailStart+416u*k;
            float prediction=0.f;
            for(uint r=lane;r<416u;r+=32u){
                float2 w=float2(field[baseF+2*r],field[baseF+2*r+1]);
                w+=float2(as_type<short2>(field[tailF+r]))/4096.f;
                prediction+=dot(w,PRE_F(r));
            }
            float voteF=simd_sum(prediction);
            if(k==mi)ownF=voteF;
            else if(voteF>peakF){peakF=voteF;otherF=int(k);}
        }
#ifdef INDEPENDENT_CURRENTS
        // Each active contact corrects its own current, not the difference.
        float promoteF=clamp(1048576.f*unitF-ownF,0.f,2097152.f*unitF);
        float suppressF=clamp(peakF,0.f,2097152.f*unitF);
#else
        // Transfer the original competitive margin and cap into the
        // unit-volley frame. Silence cannot receive a negative step.
        float gapF=clamp((1048576.f*unitF+peakF-ownF)/(otherF<0?1.f:2.f),0.f,2097152.f*unitF);
        float promoteF=gapF,suppressF=gapF;
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
#ifdef LOCAL_TURN
        // Approximate local sensitivity, not differentiation through RMS or neighbors.
        for(uint i=lane;i<416u;i+=32u){
            uint jE=i+416u*(1u-(mix32(i+0x6215u)&1u));
            float msgE=promoteF*float(field[syn+832u*(100u+mi)+jE]);
            if(otherF>=0)msgE-=suppressF*float(field[syn+832u*(100u+uint(otherF))+jE]);
            float stepE=clamp(msgE*oldSlope[i]/(134217728.f*1048576.f*unitF),-.0005f,.0005f);
            float oldE=as_type<float>(field[past+20000u+i]);
            field[past+20000u+i]=as_type<int>(clamp(oldE+stepE,-.125f,.125f));
        }
        threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
#endif
        for(uint faceF=0;faceF<2u;faceF++){
            if(faceF && otherF<0)break;
            uint k=faceF?uint(otherF):mi;
            uint baseF=syn+832u*(100u+k),tailF=tailStart+416u*k;
            float stepF=(faceF?-suppressF:promoteF)*factorF;
#endif
            for(uint r=lane;r<416u;r+=32u){
                float2 w=float2(field[baseF+2*r],field[baseF+2*r+1]);
                w+=float2(as_type<short2>(field[tailF+r]))/4096.f;
                float2 nextF=clamp(w+stepF*filtF[r],-1536.f,1536.f);
                int2 wholeF=int2(round(nextF));
#ifndef HOLD_M
                field[baseF+2*r]=wholeF.x;
                field[baseF+2*r+1]=wholeF.y;
                field[tailF+r]=as_type<int>(short2(round((nextF-float2(wholeF))*4096.f)));
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);
    }

#undef PRE_F
