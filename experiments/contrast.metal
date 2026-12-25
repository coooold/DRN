// Each patch recruits one adapting interneuron. A local normalized
// Hebbian rule estimates redundant activity. Opponent inhibition is
// bounded by the available charge and cannot excite a silent dendrite.
#ifdef CONTRAST
    uint aff=past+15000u+i;
    int weight=field[aff];
    int projection=simd_sum(weight*charge)/1024;
    int reduction=clamp(weight*projection/1024,-abs(charge),abs(charge));
#ifndef CUT_CONTRAST
    if(charge*reduction>0)charge-=reduction*3/4;
#endif
#ifndef FREEZE_AFFERENTS
    if(external || observed){
        int init=int(mix32(i+6381u)&511u)-256;
        int residual=rawSigned-weight*projection/1024;
        int step=clamp((projection*residual)/1024,-24,24);
        field[aff]=field[past+16000u+i]?clamp(weight+step,-1024,1024):init;
        field[past+16000u+i]=1;
        field[past+17000u+i]+=abs(rawSigned)-abs(charge);
    }
#endif
#endif
