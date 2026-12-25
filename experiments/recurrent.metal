#ifdef RECURRENT_INPUT
            // Learn a sparse signed prediction of incoming current, not
            // a copy of the self-rotation. Feedback is bounded separately.
            for(uint side=0;side<2u;side++){
                uint dst=i+416u*side;
                uint row=recurrent+16u*dst;
                int incoming=side?ny-(c*x+a*y)/256:nx-(a*x-c*y)/256;
                int total=0,mass=0,energy=32768;
                for(uint l=0;l<16u;l++){
                    uint src=((dst/32u+1u+l)%26u)*32u+
                             (mix32(dst*17u+l+997u)&31u);
                    int pre=oldX[src], weight=field[row+l];
                    total+=weight*pre;
                    mass+=abs(weight);
                    energy+=pre*pre;
                }
                int feedback=total/max(8192,16*mass);
                if(side)ny+=feedback;else nx+=feedback;
#if !defined(FREEZE_AFFERENTS) && !defined(PROBE_PEER) && !defined(STATIC_INPUT)
                if(observed||external){
                    int residual=clamp(incoming-total/1024,-128,128);
                    for(uint l=0;l<16u;l++){
                        uint src=((dst/32u+1u+l)%26u)*32u+
                                 (mix32(dst*17u+l+997u)&31u);
                        int step=clamp(residual*oldX[src]*128/energy,-32,32);
                        int weight=field[row+l];
                        field[row+l]=clamp(weight-weight/128+step,-256,256);
                    }
                }
#endif
            }
#endif
