#ifdef IP
        int e=x+y;
#ifndef FREEZE_AFFERENTS
        field[past+200u+k]=max(0,x-16);
        field[past+300u+k]=max(0,y-16);
#endif
#ifndef CUT_IP
        // No extra inhibition on agreement. Divisive current cannot
        // recruit a silent unit. Strength is individual to each collateral.
        x=x*256/(256+field[past+k]*min(96,max(0,maxNew-y))/64);
        y=y*256/(256+field[past+100u+k]*min(96,max(0,maxOld-signals[k/32u]))/64);
#endif
#ifndef FREEZE_AFFERENTS
        if(external || observed){
            field[past+400u+k]+=e;
            field[past+500u+k]+=e-x-y;
        }
#endif
#endif
