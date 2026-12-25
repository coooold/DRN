// Afferent activity recruits inhibitory collaterals across a local patch.
// Repeated coincident firing above the target rate grows a contact; firing
// onto a quiet cell weakens it. No cell receives a fixed functional label.
#ifdef BASKET
    int raw=abs(charge);
    uint home=past+1000u+i;
    int avgFire=field[home];
    int shunt=0;
    for(uint l=1;l<=8;l++){
        uint j=b*32u+((lane+3u*l)&31u);
        int pre=min(256,max(0,abs(newX[j])-48));
        uint siteB=past+2000u+i*8u+l-1u;
        int strength=field[siteB];
        shunt+=strength*pre;
#ifndef FREEZE_AFFERENTS
        if(external || observed){
            int delta=(field[past+11000u+i]-64)*min(256,max(0,abs(field[past+485000u+j])-48))/1024;
            field[siteB]=clamp(strength+delta-strength/512,0,1024);
        }
#endif
    }
#ifndef CUT_BASKET
    int brake=clamp(shunt/2048+(avgFire-4096)/128,0,384);
    charge=charge*256/(256+brake);
#endif
#ifndef FREEZE_AFFERENTS
    if(external || observed){
        int fired=abs(charge)>96?256:0;
        field[home]=avgFire-(avgFire+63)/64+fired;
        field[past+11000u+i]=fired;
        field[past+12000u+i]+=raw;
        field[past+13000u+i]+=raw-abs(charge);
    }
#endif
#endif
