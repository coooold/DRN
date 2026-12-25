// Paired feed-forward interneurons. A presynaptic terminal leaves a short
// eligibility trace; only independent peripheral volleys validate it.
#if defined(IP) && !defined(FREEZE_AFFERENTS)
    if(external){
        for(uint i=lane;i<200u;i+=32u){
            int tag=field[past+200u+i];
            if(tag<=0)continue;
            int w=field[past+i];
            int gain=min(64,tag);
            int dw=(i%100u==mi)?-gain:gain/4;
#ifdef VALIDATED
            // Discord alone is not evidence. Only strengthen a veto if
            // the other pathway had correctly anticipated the event.
            if(dw>0 && field[links+uint(i<100u)]!=int(mi)+1)dw=0;
#endif
            field[past+i]=clamp(w+dw-w/128,0,768);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
#endif
