// Independent pathway proposals before convergence. Each terminal leaves
// a one-volley eligibility tag for validation by peripheral activity.
#ifdef LIVE_LAYER
    int maxOld=0,maxNew=0;
    for(uint k=lane;k<100u;k+=32u){
        maxOld=max(maxOld,signals[k/32u]);
        maxNew=max(maxNew,aux[100u+k]/256);
    }
    maxOld=simd_max(maxOld);maxNew=simd_max(maxNew);
    int oldId=-1,newId=-1;
    for(uint k=lane;k<100u;k+=32u){
        if(signals[k/32u]==maxOld)oldId=int(k);
        if(aux[100u+k]/256==maxNew)newId=int(k);
    }
    int oldCount=simd_sum(int(oldId>=0)),newCount=simd_sum(int(newId>=0));
    oldId=simd_max(oldId);newId=simd_max(newId);
    if(!lane){
        field[links]=oldCount==1 && maxOld>=42 ? oldId+1:0;
        field[links+1]=newCount==1 && maxNew>=42 ? newId+1:0;
    }
    peak=0;
    for(uint k=lane;k<100u;k+=32u){
        int x=signals[k/32u],y=aux[100u+k]/256;
#ifdef CUT_OLD
        x=0; maxOld=0;
#endif
#ifdef CUT_NEW
        y=0; maxNew=0;
#endif
#ifdef SHUNT
        // Opposing populations shunt weak, unsupported activity.
        int a=x*64/(64+max(0,maxNew-y));
        int b=y*64/(64+max(0,maxOld-x));
        x=a;y=b;
#endif
#ifdef CUT_OLD
        x=0;
#endif
#ifdef CUT_NEW
        y=0;
#endif
#ifdef SIGNED_COMPACT
        signals[k/32u]=max(0,x+y);
#if defined(JOINT_CORRECTION) && !defined(FREEZE_AFFERENTS)
        field[past+160000u+k]=signals[k/32u];
#endif
#else
        signals[k/32u]=x+y;
#endif
        peak=max(peak,x+y);
    }
#endif
