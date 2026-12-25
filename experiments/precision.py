"""Precision-only substitutions on the disposable compact_rise Metal source."""


def specialize(source, condition):
    """Keep the packing, clocks, order, random keys and frozen path shared."""
    weights = condition in ("B", "D")
    membrane = condition in ("C", "D")
    full = condition == "D"
    if condition not in ("B", "C", "D"):
        raise ValueError(condition)

    def sub(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f"unexpected compact source: {old}")
        source = source.replace(old, new)

    if weights:
        # Read the very same weights for prediction, output and plasticity.
        # B preserves the integer novelty and sensory-gap interfaces.
        sub("int matched=0,alternate=0;", "float matched=0,alternate=0;")
        sub("int current=0;", "float current=0;")
        sub("int margin=simd_sum", "float margin=simd_sum")
        sub("clamp(margin/4096,0,224)", "clamp(margin/4096.f,0.f,224.f)" if full
            else "clamp(int(margin/4096.f),0,224)")
        for row, count in (("100u*g+k", 1), ("k+100u", 1), ("100u*h+k", 1)):
            read = f"field[syn+832u*({row})+j]"
            sub(read, f"as_type<float>({read})", count)
        sub("int v=0;", "float v=0;", 2)
        sub("max(0,v)/16;", "int(max(0.f,v)/16.f);")
        sub("int topMin=0,otherMin=-1,ownMin=0;",
            "float topMin=0,ownMin=0; int otherMin=-1;")
        sub("int strongest=simd_max(topMin);", "float strongest=simd_max(topMin);")
        sub("int gap=clamp((1048576+strongest-simd_sum(ownMin))/(opponent<0?1:2),0,2097152);",
            ("float" if full else "int") +
            " gap=clamp((1048576.f+strongest-simd_sum(ownMin))/(opponent<0?1.f:2.f),0.f,2097152.f);")
        sub("int change=int(round(eta*float(oldX[j])));", "float change=eta*float(oldX[j]);")
        for sign in "+-":
            sub(f"field[q]=clamp(field[q]{sign}change,-1536,1536);",
                f"field[q]=as_type<int>(clamp(as_type<float>(field[q]){sign}change,-1536.f,1536.f));")
        sub("""float2 w=float2(field[baseF+2*r],field[baseF+2*r+1]);
                w+=float2(as_type<short2>(field[tailF+r]))/4096.f;""",
            "float2 w=as_type<float2>(int2(field[baseF+2*r],field[baseF+2*r+1]));", 3)
        sub("""int2 wholeF=int2(round(nextF));
#ifndef HOLD_M
                field[baseF+2*r]=wholeF.x;
                field[baseF+2*r+1]=wholeF.y;
                field[tailF+r]=as_type<int>(short2(round((nextF-float2(wholeF))*4096.f)));""",
            """
#ifndef HOLD_M
                field[baseF+2*r]=as_type<int>(nextF.x);
                field[baseF+2*r+1]=as_type<int>(nextF.y);""")

    if membrane:
        # C truncates only on leaving the recurrent state for integer release.
        sub("int x=field[membrane+i],y=field[membrane+416u+i];",
            "float x=as_type<float>(field[membrane+i]),y=as_type<float>(field[membrane+416u+i]);")
        sub("int nx=x,ny=y;", "float nx=x,ny=y;")
        sub("int radius=256-24*novelty/256;", "float radius=256.f-24.f*novelty/256.f;")
        sub("int leakRise=24*max(0,novelty-(priorRise?priorRise:256))/256;",
            "float leakRise=24.f*max(0.f,float(novelty)-(priorRise?float(priorRise):256.f))/256.f;")
        sub("int a=int(round(cos(angle)*radius)),c=int(round(sin(angle)*radius));",
            "float a=cos(angle)*radius,c=sin(angle)*radius;")
        scalar = "float" if full else "int"
        sub("int pxR=clamp(nx,-640,640),pyR=clamp(ny,-640,640);",
            f"{scalar} pxR=clamp(nx,-640.f,640.f),pyR=clamp(ny,-640.f,640.f);")
        sub("int v=field[membrane+j]=clamp(h?ny:nx,-640,640);",
            "float stateV=clamp(h?ny:nx,-640.f,640.f);\n"
            f"            field[membrane+j]=as_type<int>(stateV); {scalar} v=stateV;")

    if full:
        # D keeps FP32 up to the common integer motor-current boundary.
        for key in ("arrival[2]", "novelty", "dx", "dy", "peerXR", "peerYR",
                    "jointR", "outD=rawD", "poolRms", "peerRms", "powerMin"):
            sub("int " + key, "float " + key)
        sub("int priorRise=field[riseSlot];", "float priorRise=as_type<float>(field[riseSlot]);")
        sub("field[riseSlot]=novelty;", "field[riseSlot]=as_type<int>(novelty);")
        sub("threadgroup int oldX", "threadgroup float oldX")
        sub("int rawD=clamp(v,-768,768);", "float rawD=clamp(v,-768.f,768.f);")
        sub("int releaseRes=clamp(int(round(float(outD)*gainRms)),-768,768);",
            "float releaseRes=clamp(outD*gainRms,-768.f,768.f);")
        sub("int u=oldX[j]=field[past+485000u+j];",
            "float u=oldX[j]=as_type<float>(field[past+485000u+j]);")
        sub("*field[past+485000u+j];", "*as_type<float>(field[past+485000u+j]);", 2)
        sub("newX[j]=field[past+485000u+j]=releaseRes;",
            "newX[j]=releaseRes; field[past+485000u+j]=as_type<int>(releaseRes);")
        sub("max(500000,simd_sum(powerMin))", "max(500000.f,simd_sum(powerMin))")
    return source
