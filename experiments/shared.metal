#ifdef SHARED_INPUT

                // Activated afferents recall the other branch's average
                // coincident current into their own paired compartment.
                uint siteS=past+71000u+416u*r+i;
                int bitsS=field[siteS];
                int2 assocS=int2(int(uint(bitsS)<<16)>>16,bitsS>>16);
                int2 bridgeS=clamp(assocS/128,int2(-32),int2(32));
                nx+=bridgeS.x; ny+=bridgeS.y;
#if !defined(FREEZE_AFFERENTS) && !defined(PROBE_PEER) && !defined(STATIC_INPUT)
                if(h?external:observed){
                    uint meanS=branchS+4u+2u*h;
                    int2 avgS=int2(field[meanS],field[meanS+1]);
                    int2 acS=int2(v,w)-avgS/64;
                    field[meanS]+=acS.x;
                    field[meanS+1]+=acS.y;
                    if(h)sy=acS;else sx=acS;
                    int2 targetS=(h?tx:ty)*64;
                    assocS=clamp(assocS+(targetS-assocS)/16,int2(-16384),int2(16384));
                    field[siteS]=int((uint(assocS.x)&65535u)|(uint(assocS.y)<<16));
                }
#endif
#endif
