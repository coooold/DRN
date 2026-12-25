#ifdef SLOW_FEATURE
        // Sparse projection with a fixed self anchor. Apply the same
        // weights to both volleys before measuring temporal variation.
        uint row=recurrent+16u*i;
        int now=0,prev=0,mass=0;
        for(uint l=0;l<16u;l++){
            uint src=((i/32u+1u+l)%26u)*32u+(mix32(i*17u+l+997u)&31u);
            int w=field[row+l];
            now+=w*newX[src];prev+=w*oldX[src];mass+=abs(w);
        }
        int denom=max(1024,mass);
        int u=newX[i]+now/denom, v=oldX[i]+prev/denom;
        charge+=now/denom;
#if !defined(FREEZE_AFFERENTS) && !defined(PROBE_PEER)
        if(observed||external){
            uint mean=recurrent+14000u+i;
            int center=field[mean]/128;
            field[mean]+=u-center;
            int du=clamp(u-v,-384,384);
            int ac=clamp(u-center,-384,384);
            // Contrast temporal derivative energy against centered variance.
            for(uint l=0;l<16u;l++){
                uint src=((i/32u+1u+l)%26u)*32u+(mix32(i*17u+l+997u)&31u);
                int grad=ac*newX[src];
#ifndef VARIANCE_ONLY
                grad-=du*(newX[src]-oldX[src]);
#endif
                int w=field[row+l];
                field[row+l]=clamp(w-w/64+clamp(grad/4096,-12,12),-192,192);
            }
        }
#endif
#endif
