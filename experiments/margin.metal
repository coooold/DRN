#ifdef MARGIN_UPDATE
    // Per bundle compare with the strongest positive non-lesson
    // channel. Silence is a fixed zero-current competitor, not a label.
    threadgroup int opponentM[6], correctionM[6];
    for(uint h=0;h<2u;h++)if(h?external:observed)for(uint g=0;g<3u;g++){
        uint slot=3u*h+g, baseM=200u*g+100u*h;
        int goalM=lesson3[slot], highM=0, rivalM=-1;
        for(uint k=lane;k<100u;k+=32u)if(int(k)!=goalM){
            int v=votes3[baseM+k];
            if(v>highM){highM=v;rivalM=int(k);}
        }
        int peakM=simd_max(highM);
        rivalM=simd_max(highM==peakM?rivalM:-1);
        if(!lane){
            opponentM[slot]=rivalM;
            int gapM=goalM<0?0:1048576+peakM-votes3[baseM+uint(goalM)];
            correctionM[slot]=clamp(gapM/(rivalM<0?1:2),0,2097152);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
