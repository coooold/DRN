    // Reuse existing 832 compartments; no identity has a privileged target.
    // A compartment's paired E/I components belong to the same local group.
    threadgroup int rate3[6], confident3[6], votes3[600], power3[3], choice3[6], grade3[6], lesson3[6];
    // Eligibility lives on a local lateral contact. Only a future
    // independently observed activation can validate the recipient's gain.
    constexpr uint credit3=stats+6000u;
    constexpr uint health=stats+2000u, trace3=stats+3000u;
    for(uint g=0;g<3;g++){
        int localPower=simd_sum((lane%3u==g)?(normsLocal[0]+normsLocal[1]):0);
        if(!lane)power3[g]=max(320000,localPower);
    }
#if defined(PROBE_PEER) || defined(LIVE_LAYER)
    // Test only. The examiner can silence all but one incoming bundle.
    for(uint k=lane+100u;k<200u;k+=32u){
        int out3=0;
        #ifdef LIVE_LAYER
        uint selected=3u;
#else
        uint selected=uint(field[trace3+90u]);
#endif
        for(uint j=0;j<832u;j++)
            if(selected==3u || (j%32u)%3u==selected)out3+=field[syn+832u*k+j]*newX[j];
        aux[k]=max(0,out3)/(selected==3u?48:16);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#endif
#ifndef PROBE_PEER
    // Simultaneous proposals; predictions use only old activity.
    for(uint k=lane;k<200u;k+=32u)if(k<100u?observed:external){
        int sums[3]={0,0,0};
        for(uint j=0;j<832u;j++) sums[(j%32u)%3u]+=field[syn+832u*k+j]*oldX[j];
        for(uint g=0;g<3;g++)votes3[g*200u+k]=sums[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint h=0;h<2;h++)if(h?external:observed)for(uint g=0;g<3;g++){
        uint addr=200u*g+h*100u;
        int top=0;
        for(uint k=lane;k<100u;k+=32u)top=max(top,votes3[addr+k]/1024);
        top=simd_max(top);
        int runner=0,who=-1;
        for(uint k=lane;k<100u;k+=32u){
            int v=votes3[addr+k]/1024;
            if(v==top)who=int(k);
            else runner=max(runner,v);
        }
        int n=simd_sum(int(who>=0));
        who=simd_max(who);runner=simd_max(runner);
        if(!lane){
            int trust=who>=0?field[health+addr+uint(who)]:0;
            choice3[3u*h+g]=who;
            int gap=top-runner;
            confident3[3u*h+g]=int(n==1 && top>=192 && gap>=64);
            // Only substantial predictions incur a debt. Allow a strong
            // signal to teach only after independent confirmation.
            bool permit=trust>0 && gap>=112;
            grade3[3u*h+g]=(confident3[3u*h+g]!=0 && permit)?
                min(trust,256)+min(gap,768):0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane<6u){
        uint h=lane/3u, g=lane%3u;
        if(h?external:observed){
            uint actual=h?mi:vi;
            uint metric=trace3+40u*h;
            bool direct=(mix32(ev.x^(g*0x77b95a11u)^0xfce2397u)&3u)==0u;
            int tutor=-1, best=0;
            uint cuts=uint(field[trace3+91u]);
            for(uint r=0;r<3;r++){
                if(r==g || (cuts&(1u<<(3u*r+g)))) continue;
                int rank=grade3[3u*h+r];
                if(rank>0){
                    uint z=uint(choice3[3u*h+r]);
                    int load=field[past+371000u+h*100u+z];
                    int value=field[credit3+(3u*r+g)*200u+h*100u+z]>>16;
                    rank=max(0,rank+value)*256/(256+load);
                }
                // Recipient veto. Shared certainty cannot pay twice.
                // Competing confident but inconsistent donors inhibit one another.
                if(rank<=grade3[lane])continue;
                if(tutor>=0 && choice3[3u*h+r]!=choice3[3u*h+uint(tutor)]){
                    int opp=best;
                    best=max(0,best-rank);
                    rank=max(0,rank-opp);
                }
                if(rank>best){best=rank;tutor=int(r);}
            }
            uint incoming=h*100u+actual;
            // Evaluate the student's own pre-outcome activity, even if a
            // peer is currently offering a different prediction.
            for(uint r=0;r<3u;r++)if(r!=g){
                uint q=credit3+(3u*r+g)*200u+incoming;
                int x=field[q],tag=x&65535;
                if(tag!=0){
                    int value=x>>16;
                    int loss=abs(1024-votes3[200u*g+incoming]/1024);
                    value=clamp(value-value/8+(tag-1-loss)/4,-320,320);
                    field[q]=int(uint(value)<<16);
                }
            }
            int lesson=-1;
            if(direct){
                lesson=int(actual);
                field[metric+18u+g]++;
            }else if(tutor>=0 && best>=192){
                lesson=choice3[3u*h+uint(tutor)];
                uint edge=3u*uint(tutor)+g;
                uint dst=h*100u+uint(lesson);
                uint site3=credit3+edge*200u+dst;
                int loss=min(60000,abs(1024-votes3[g*200u+dst]/1024));
                field[site3]=(field[site3]&~65535)|(loss+1);
                field[trace3+100u+h*900u+edge*100u+uint(lesson)]++;
                field[metric+edge]++;
                field[metric+9u+edge]+=int(uint(lesson)==actual);
            }
            // Neuromodulation follows evidence. A tutor cannot supply
            // more plastic drive than an independent peripheral outcome.
            rate3[lane]=direct?12:clamp(best/112,2,7);
            lesson3[lane]=lesson;
            if(grade3[lane]>0 && uint(choice3[lane])==actual){
                uint base3=trace3+2000u+lane*100u;
                uint q=base3+uint(choice3[lane]);
                if(field[q]++==0 && ++field[metric+27u+g]==5)
                    field[metric+30u+g]=field[metric+33u+g]+1;
            }
            if(grade3[lane]>0){
                field[metric+21u+g]++;
                field[metric+24u+g]+=int(uint(choice3[lane])==actual);
            }
            field[metric+33u+g]++;
            // Only independently observed outcomes validate proposals.
            // Update after all proposals; never endorse another peer's label.
            if(confident3[lane]){
                uint q=health+200u*g+100u*h+uint(choice3[lane]);
                int prior=field[q];
                field[q]=clamp(prior-prior/8+(uint(choice3[lane])==actual?64:-48),-96,512);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=lane;k<200u;k+=32u)if(k<100u?observed:external){
        float step3[3];
        for(uint g=0;g<3;g++){
            int who=lesson3[3u*(k/100u)+g];
            int err=clamp((who==int(k%100u)?1048576:0)-votes3[200u*g+k],-2097152,2097152);
            step3[g]=who<0?0.f:float(rate3[3u*(k/100u)+g])*0.0625f*float(err)/float(power3[g]);
        }
        for(uint j=0;j<832u;j++){
            uint a=syn+832u*k+j;
            field[a]=clamp(field[a]+int(round(step3[(j%32u)%3u]*float(oldX[j]))),-1536,1536);
        }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
