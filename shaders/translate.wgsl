// Runtime block compiler. emit("...") inserts a literal WGSL fragment into
// the output dictionary. Numbers between fragments are unsigned literals.
const HEAT = 0xc0000u;
const META = 0x1c0000u;
const MAX_OPS = 704u;
@group(0) @binding(0) var<storage, read> ram: array<u32>;
@group(0) @binding(1) var<storage, read> code: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read_write> masks: array<u32>;
@group(0) @binding(4) var<storage, read> tables: array<u32>;
// Micro-op records for hosts that build blocks without the WGSL text
// (shaders/translate_records.md). Written at the decisions that emit tokens.
@group(0) @binding(7) var<storage, read_write> records: array<u32>;
const R_VERSION = 1u;
const R_OPS = 8u;
const R_BLOCKS = R_OPS + 5u*MAX_OPS;
const R_CASES = R_BLOCKS + 8u*MAX_OPS;
const R_LOADS = R_CASES + MAX_OPS;
const R_WORDS = R_LOADS + MAX_OPS;

@compute @workgroup_size(64)
fn scan(@builtin(global_invocation_id) id: vec3u) {
    var mask = 0u;
    let threshold = max(16u, ram[META] / select(5000u, 2200u, ram[META+1u]==1u));
    for (var i=0u; i<32u; i++) {
        let pc = 32u*id.x+i;
        if (ram[HEAT+pc] & 0xffffffu) >= threshold { mask |= 1u << i; }
    }
    masks[id.x] = mask;
}

var<private> cursor: u32;
var<private> length: u32;
var<private> cycles: u32;
var<private> count: u32;
var<private> ended: bool;
var<private> width8: bool;
var<private> nops: u32;
var<private> blocks: u32;
var<private> hits: u32;
var<private> checked_ds: bool;
var<private> compact: bool;
// Record words of the op being emitted, committed with it (block()).
var<private> rw1: u32;
var<private> rw2: u32;
var<private> rw3: u32;
var<private> flagRec: u32;
var<private> cases: u32;
var<private> pool: u32;

fn put(v:u32) { out[cursor] = v; cursor++; }
fn num(v:u32) { put(0x80000000u | v); }
fn reg(i:u32) {
    if i == 8u { emit("0u"); }
    else if i>=10u { emit("s"); num(i-10u); }
    else { emit("r"); num(i); }
}
fn value(i:u32) {
    if width8 && i<8u {
        emit("("); reg(i&3u);
        if i>=4u { emit(">>8u)"); } else { emit("&255u)"); }
    } else { reg(i); }
}
fn dest(i:u32) {
    if width8 && i<8u {
        reg(i&3u); emit("=("); reg(i&3u);
        if i>=4u { emit("&255u)|(("); } else { emit("&65280u)|("); }
    } else { reg(i); emit("=("); }
}
fn finish(i:u32) {
    if width8 && i>=4u && i<8u { emit(")<<8u);"); }
    else { emit(");"); }
}
fn account() {
    emit("blk_cyc+="); num(cycles); emit("u;tot_insts+="); num(count); emit("u;");
}
fn advance(delta:u32) {
    emit("ip=(ip+"); num(delta&65535u); emit("u)&65535u;");
}
// Stop removing flag writes at any observable exit. A following full
// overwrite can discard the previous write if nothing read it first.
var<private> flagStart:u32;
var<private> flagEnd:u32;
var<private> flagOp:u32;
var<private> needsCarry:bool;
fn use_carry() {
    if flagOp>=10u {flagStart=0u;}
    needsCarry=true;
}
fn discard_flags() {
    if flagStart!=0u {
        let saved=cursor;
        cursor=flagStart;
        var fate=2u;
        if needsCarry {
            if flagOp==0u {emit("flags=(flags&~1u)|u32(v<a);");fate=3u;}
            else if flagOp==5u || flagOp==7u {emit("flags=(flags&~1u)|u32(a<b);");fate=4u;}
            else {emit("flags=flags&~1u;");fate=5u;}
        }
        let r=R_OPS+5u*flagRec+1u;
        records[r]=(records[r]&~7u)|fate;
        while cursor<flagEnd { emit(""); }
        cursor=saved;
        flagStart=0u;
    }
}
fn side_exit() {
    flagStart=0u;
    emit("){"); advance(length); account(); emit("bail=true;break;}");
}
// Keep the memory writes for side exits. Forward a matching POP until
// a possible aliasing store or an explicit SP change invalidates the stack.
var<private> depth:u32;
var<private> slotId:u32;
var<private> evenBP:bool;
var<private> slots:array<u32,16>;
var<private> bpDepth:u32;
// Save slot names in the outer block so later bundles can reuse them.
fn save_slot() -> u32 {
    if depth==16u {depth=0u; bpDepth=0u;}
    let id=slotId;
    if (rw2&0x300u)==0u {rw2|=id;}
    rw2+=0x100u;
    slots[depth]=id;
    slotId++;
    depth++;
    return id;
}
// Check all pushes in a bundle before modifying any register or memory.
fn guard_push(n:u32) {
    if !compact || n==0u { return; }
    rw1|=512u;
    emit("if(r4<");num(n);emit("u||stk_bad(ss_base+r4-");num(n);emit("u,safe_stk_pg,safe_stk_min)||((ss_base+r4-1u)>>12u)!=safe_stk_pg");
    side_exit();
}
fn push(i:u32, next:u32) {
    let id=save_slot();
    emit("}let saved");num(id);emit("=");
    if i==14u { emit("((ip+"); num(next); emit("u)&65535u)"); }
    else { reg(i); }
    emit(";{r4=(r4-2u)&65535u;m_w16a(ss_base+r4,saved");num(id);emit(");");
}
// Only an unmodified SS:[BP+disp] word can name a saved argument.
fn stack_arg(u:vec4u, add:u32)->bool {
    let off=(u.y&65535u)+add;
    if bpDepth==0u || !evenBP || (u.x&0x3c000000u)!=0x28000000u || (u.z&3u)!=0u ||
       (off&1u)!=0u || off>=2u*bpDepth || depth<bpDepth {return false;}
    let slot=slots[bpDepth-1u-off/2u];
    rw3|=(0x100u|slot)<<(9u*(add/2u));
    emit("saved");num(slot);
    return true;
}
fn pop(i:u32) {
    if i==14u { emit("ip"); } else { reg(i); }
    var e=0u;
    if depth>0u {
        depth--;
        e=0x100u|slots[depth];
        emit("=saved");num(slots[depth]);emit(";r4=(r4+2u)&65535u;");
    } else {
        emit("=m_r16a(ss_base+r4);r4=(r4+2u)&65535u;");
    }
    // Two pop entries fit w2. A third (POP BP + RETF) goes in w1.
    let n=(rw2>>10u)&3u;
    if n<2u {rw2|=e<<(12u+9u*n);} else {rw1|=e<<14u;}
    rw2+=0x400u;
}
fn address(u:vec4u, size:u32, load:bool) {
    let segment=(u.x>>26u)&3u;
    // Compact code checks data accesses independently of the stack segment.
    let useDS=segment==3u && !checked_ds && ((compact && size!=0u) || (load && (u.x&0x30000000u)==0x20000000u));
    if useDS {
        rw1|=1u<<6u;
        emit("if(s3>0x9000u");
        if load { emit("&&(s3<0xc000u||s3>0xf000u)"); }
        side_exit();
    } else if size!=0u && segment==3u && !checked_ds {
        rw1|=2u<<6u;
        emit("if(s3!=s2"); side_exit();
        checked_ds=true;
    }
    if size!=0u && segment==0u {
        emit("if(s0>0x9000u"); side_exit();
    }
    let b=(u.x>>28u)&3u;
    let i=u.z&3u;
    emit("let ea=(");
    if b==1u { emit("r3+"); }
    if b==2u { emit("r5+"); }
    if i==1u { emit("r6+"); }
    if i==2u { emit("r7+"); }
    num(u.y&65535u); emit("u)&65535u;");
    if size==0u { return; }
    if size>1u && (b|i)!=0u && !(size==2u && evenBP && b==2u && i==0u && (u.y&1u)==0u) {
        rw1|=256u;
        emit("if(");
        if size==4u { emit("(ea>65532u)|((ea&1u)!=0u)"); }
        else { emit("(ea&3u)==3u"); }
        side_exit();
    }
    if useDS {emit("let p=(s3<<4u)+ea;");}
    else if segment>=2u {emit("let p=ss_base+ea;");}
    else {emit("let p=(s0<<4u)+ea;");}
}
// Use constant operators so the driver sees the guest expression directly.
fn expr(op:u32,mask:u32) {
    if op==8u {emit("b");return;}
    if op==9u {emit("ea");return;}
    emit("(a");
    switch op {
        case 0u: {emit("+b");}
        case 1u: {emit("|b");}
        case 2u: {emit("+b+(flags&1u)");}
        case 3u: {emit("-b-(flags&1u)");}
        case 4u: {emit("&b");}
        case 6u: {emit("^b");}
        case 10u: {emit("<<(b&31u)");}
        case 11u: {emit(">>(b&31u)");}
        default: {emit("-b");}
    }
    emit(")&");num(mask);emit("u");
}
fn hot(pc:u32) -> bool {
    return (masks[pc>>5u]&(1u<<(pc&31u)))!=0u;
}

// A hot forward branch can hide an alternate path during profiling.
// Mark complete bundles only. The normal block guards validate both paths.
fn include_arm(start:u32, end:u32) {
    var p=start;
    while p<end {
        let u=code[p];
        let len=(u.z>>12u)&15u;
        if len==0u || p+len>end {break;}
        masks[p>>5u]|=1u<<(p&31u);
        if (u.z>>31u)!=0u || (u.x&0x8000000fu)==0x80000007u {break;}
        p+=len;
    }
}

// Join short register-only branches or follow a hot target directly.
var<private> follow:u32;
var<private> joinAt:u32;
var<private> joinCost:u32;
var<private> joinCount:u32;

fn can_join(p:u32,skip:u32) -> bool {
    if skip==0u || skip>24u || p+skip>=0xa0000u {return false;}
    var off=0u;
    while off<skip {
        let u=code[p+off];
        let len=(u.z>>12u)&15u;
        if len==0u || (u.x&0x800e0000u)!=0u || (u.z>>31u)!=0u ||
           ((u.x>>4u)&15u)==4u || ((u.w>>3u)&15u)==4u {return false;}
        off+=len;
    }
    return off==skip;
}

// Full blocks guard DS == SS. Read each aligned RAM word once at entry,
// stopping at any possible store. The segment guard still gates its use.
var<private> preload:array<u32,48>;
var<private> loads:u32;
var<private> canRead:bool;
fn prefetched(u:vec4u) -> bool {
    if !canRead || (u.x&0x3c000000u)!=0x0c000000u || (u.z&3u)!=0u || (u.y&1u)!=0u { return false; }
    let word=(u.y&65535u)>>2u;
    var id=0u;
    while id<loads && preload[id]!=word { id++; }
    if id==loads { preload[id]=word; loads++; }
    rw3|=(0x40u|id)<<18u;
    emit("ahead");num(id);
    if (u.x>>31u)==0u {
        if (u.y&2u)==0u {emit("&65535u");} else {emit(">>16u");}
    }
    return true;
}
fn standard(u:vec4u, next:u32, pc:u32) -> bool {
    let x=u.x; let y=u.y; let z=u.z; let w=u.w;
    let op=x&15u; let d=(x>>4u)&15u;
    let fm=(x>>24u)&3u;
    let size=select(2u,1u,width8);
    let mask=select(65535u,255u,width8);
    let imm=(x&65536u)!=0u;
    if op>=10u && !imm {
        emit("if((r1&31u)>="); num(size*8u); emit("u"); side_exit();
    }
    // Absolute word operands can cross a packed RAM word at a known offset.
    let split=size==2u && (y&3u)==3u && (x&0x30000000u)==0u && (z&3u)==0u;
    // A redundant MOV byte CS:[disp],imm can still have a paired ALU operation.
    let code_store=x==0x44058898u && (z&0xc0000ff3u)==0x40000980u;
    if code_store {
        emit("if(cs_base>0x90000u||m_r8(cs_base+");num(y&65535u);emit("u)!=");num((w>>16u)&255u);emit("u");side_exit();
    } else if (x&0x60000u)!=0u {
        if ((x>>26u)&3u)<2u && ((x&0x40000u)!=0u || ((x>>26u)&3u)==1u) { return false; }
        if split && ((y&65535u)==65535u || (compact && (x&0x40000u)!=0u)) { return false; }
        address(u,size,(x&0x40000u)==0u);
        if compact && (x&0x40000u)!=0u {
            emit("if(stk_bad(p,safe_stk_pg,safe_stk_min)&&is_code_range(p,");num(size);emit("u)");side_exit();
        }
    } else if op==9u { address(u,0u,false); }
    if (x&0x20000u)!=0u {
        let i=(z>>4u)&15u;
        if i==8u || i>9u { return false; }
        dest(i);
        if width8 { emit("m_r8(p)"); } else if split { emit("m_r16(p)"); } else if !prefetched(u) && !stack_arg(u,0u) { emit("m_r16a(p)"); }
        finish(i);
    }
    if op==2u || op==3u {use_carry();}
    if d!=8u || fm!=0u {
        emit("let a="); value((x>>8u)&15u); emit(";let b=");
        if imm { num(select(y,w>>16u,(z&0x40000000u)!=0u)&mask); emit("u"); }
        else { value((x>>12u)&15u); }
        emit(";let v=");
        expr(op,mask);
        emit(";");
        if d!=8u { dest(d); emit("v"); finish(d); }
        if fm!=0u {
            if fm==1u && op<10u {discard_flags();}
            // A zero shift count preserves all flags.
            flagStart=cursor;
            flagRec=nops; rw1|=1u;
            flagOp=select(op,16u,fm!=1u || op==2u || op==3u);
            needsCarry=false;
            if op>=10u { emit("if (b&31u)!=0u {"); }
            emit("flags=alu_flags("); num(op); emit("u,a,b,v,flags&1u,"); num(mask);
            emit("u,"); num((mask+1u)/2u); emit("u,"); num(fm); emit("u,flags);");
            if op>=10u { emit("}"); }
            flagEnd=cursor;
        }
    }
    if ((w>>3u)&15u)<8u {
        if (w&7u)==2u || (w&7u)==3u {use_carry();}
        emit("{let a=");
        reg((w>>7u)&15u); emit(";let b=");
        if (w&32768u)!=0u { num(w>>16u); emit("u"); }
        else { reg((w>>11u)&15u); }
        emit(";");reg((w>>3u)&7u);emit("=");expr(w&7u,65535u);emit(";}");
    }
    if (x&0x40000u)!=0u && !code_store {
        depth=0u;
        if width8 { emit("m_w8(p,"); } else if split { emit("m_w16(p,"); } else { emit("m_w16a(p,"); }
        value((z>>8u)&15u); emit(");");
    }
    if (x&0x80000u)!=0u {
        // Register comparisons may have their Jcc patched after profiling.
        // Keep the live-condition test in sync with validate().
        flagStart=0u;
        let destPC=length+(y>>16u);
        let forward=destPC>next && d!=4u && ((w>>3u)&15u)!=4u && ((z>>4u)&15u)!=4u;
        let fall=pc-length+next;
        let targetPC=pc-length+destPC;
        let hotTarget=forward && destPC<512u && targetPC<0xa0000u && hot(targetPC);
        if hotTarget && targetPC-fall<=96u &&
           (ram[HEAT+pc]&0xffffffu)>=max(32u,ram[META]/5000u) {
            include_arm(fall,targetPC);
            rw1|=1u<<13u;
        }
        let join=forward && can_join(fall,destPC-next);
        let take=hotTarget && !join && !hot(fall);
        if join {emit("}if(!eval_cc("); rw1|=3u<<3u;}
        else if take {emit("if(!eval_cc("); follow=destPC; rw1|=2u<<3u;}
        else {emit("if(eval_cc("); rw1|=1u<<3u;}
        if (z&0x20000000u)!=0u || (x&0x7000fu)==7u {emit("(uops[");num(pc);emit("u].x>>20u)&15u"); rw1|=32u;}
        else {num((x>>20u)&15u);emit("u");}
        emit(",flags)){");
        if join {
            joinAt=destPC;
            joinCost=cycles+((z>>20u)&63u);
            joinCount=count+((z>>16u)&15u);
            emit("{");
            return true;
        }
        advance(select(destPC,next,take));
        emit("blk_cyc+=");num(cycles+((u.z>>20u)&63u));emit("u;tot_insts+=");num(count+((u.z>>16u)&15u));emit("u;break;}");
    } else if (z>>31u)!=0u {
        advance(length+(y>>16u)); ended=true;
    }
    // An even immediate stack adjustment preserves alignment, but loses saved slots.
    if !ended && ((!width8 && (d==4u || ((x&0x20000u)!=0u && ((z>>4u)&15u)==4u))) ||
        ((w>>3u)&15u)==4u) {
        depth=0u;
        let evenAdjust=(x&0x20000u)==0u && imm && (op==0u || op==5u) && ((x>>8u)&15u)==4u && d==4u &&
            (select(y,w>>16u,(z&0x40000000u)!=0u)&1u)==0u && ((w>>3u)&15u)!=4u;
        if !evenAdjust { advance(next);ended=true; }
    }
    return true;
}

fn rare(u:vec4u, next:u32) -> bool {
    let x=u.x; let y=u.y;
    let op=x&15u; let f=(x>>4u)&15u; let g=(x>>8u)&15u; let h=(x>>12u)&15u;
    let seg=(x>>26u)&3u;
    switch op {
        case 0u: {
            if compact && (f==7u || f==3u) && g<=1u && seg==3u {
                let sz=1u+g;
                if f==3u {
                    emit("let n=r1;if(n==0u||n>256u||blk_cyc+");
                    num(cycles);emit("u+n*3u>=tgt_cyc"); side_exit();
                } else { emit("let n=1u;"); }
                emit("let src=(s3<<4u)+r6;let dst=(s0<<4u)+r7;let nb=n*");num(sz);emit("u;");
                emit("if((flags&F_DF)!=0u||r6+nb>65536u||r7+nb>65536u||src+nb>0xa0000u||dst+nb>0xa0000u||is_code_range(dst,nb)");side_exit();
                if f==3u {
                    emit("copy_ram(src,dst,nb,");num(sz);emit("u);blk_cyc+=n*3u-4u;tot_insts+=n-1u;r1=0u;");
                    advance(next);ended=true;
                } else if sz==1u { emit("m_w8(dst,m_r8(src));"); }
                else { emit("m_w16(dst,m_r16(src));"); }
                emit("r6=(r6+nb)&65535u;r7=(r7+nb)&65535u;");
                depth=0u;
                return true;
            }
            // Sequencer data port with an active planar map mask.
            if f!=4u || g!=0u { return false; }
            emit("if((r2!=0x3c5u)|(st.vga_seq_idx!=2u)|(w_pit.vga_mode!=2u)"); side_exit();
            emit("st.vga_sr[2]=r0&255u; w_pit.vga_mm32=plane_mask(r0);");
        }
        case 3u: {
            // Arithmetic shift with dead flags.
            if width8 || ((x>>24u)&3u)!=0u || f==4u { return false; }
            emit("let n=");
            if (x&65536u)!=0u { num(y&31u); emit("u"); }
            else { emit("r1&31u"); }
            emit(";if(n>=16u"); side_exit();
            reg(f); emit("=u32((i32(");reg(f);emit("<<16u)>>16u)>>n)&65535u;");
        }
        case 4u: {
            if g==4u || (f==1u && (h==4u || h>=14u)) { return false; }
            if f==2u {
                guard_push(select(2u,4u,(x&65536u)!=0u));
                push(5u,0u); emit("r5=r4;");
                if (x&65536u)!=0u { push(g,0u); }
            } else if f<=3u && g<14u {
                guard_push(select(2u,4u,f==1u || f==3u));
                push(g,0u);
                if f==1u { push(h,0u); }
                if f==3u { push(14u,next); advance(next+y); ended=true; }
            } else { return false; }
        }
        case 5u: {
            if f>1u || g>=8u || h>=8u || g==4u || h==4u { return false; }
            pop(g);
            if f==1u { pop(h); }
        }
        case 6u: {
            guard_push(select(select(0u,4u,f==1u),2u,f==0u));
            if f==0u { push(14u,next); advance(next+y); }
            else {
                if f==1u { push(11u,0u); push(14u,next); }
                emit("ip="); num(y&65535u); emit("u;s1="); num(y>>16u); emit("u;cs_base=s1<<4u;");
            }
            ended=true;
        }
        case 7u: {
            if (f&4u)!=0u {
                depth=0u;emit("if((r5&1u)!=0u"); side_exit(); emit("r4=r5;");
            }
            if (f&2u)!=0u { pop(5u); }
            pop(14u);
            if (f&1u)!=0u { pop(11u); emit("cs_base=s1<<4u;"); }
            if (y&65535u)!=0u { emit("r4=(r4+");num(y&65535u);emit("u)&65535u;"); }
            ended=true;
        }
        case 8u: {
            if compact && f==0u && g!=4u {
                emit("let tmp=r0;r0=");reg(g);emit(";");reg(g);emit("=tmp;");
            } else if f==2u { emit("r2=select(0u,65535u,r0>=32768u);"); }
            else if f==3u && g!=4u { reg(g); emit("="); reg(h+10u); emit(";"); }
            else if f==4u {
                reg(select(10u,13u,h!=0u)); emit("="); reg(g); emit(";");
                ended=h!=0u;
                if ended { advance(next); }
            } else { return false; }
        }
        case 9u: {
            if !compact {return false;}
            if f==0u { emit("r1=(r1-1u)&65535u;"); }
            emit("ip=(ip+select(");num(next);emit("u,");num((length+(y>>16u))&65535u);
            if f==0u { emit("u,r1!=0u))&65535u;"); } else { emit("u,r1==0u))&65535u;"); }
            ended=true;
        }
        case 10u,12u,13u: {
            if compact && op==12u && f==1u {return false;}
            if op==13u && (f==6u || f==7u) {guard_push(select(2u,4u,f==7u));}
            if op==12u && f==1u {depth=0u;}
            if seg<2u && !(seg==0u && op==12u && f==0u) { return false; }
            if op==13u && f==6u {
                if (y&3u)==3u { return false; }
                let id=save_slot();
                emit("}var saved");num(id);emit(":u32;{");
                address(u,2u,false);
                emit("saved");num(id);emit("=m_r16a(p);r4=(r4-2u)&65535u;m_w16a(ss_base+r4,saved");num(id);emit(");");
                return true;
            }
            // MOV ES/DS, [ea]. A new DS must pass its own segment check.
            if op==10u && f==3u {
                if (y&65535u)==65535u { return false; }
                address(u,2u,true);
                reg(g+10u); emit("=m_r16(p);");
                if g==3u { checked_ds=false; }
                return true;
            }
            let direct=(x&0x30000000u)==0u && (u.z&3u)==0u;
            if (y&65535u)>65532u || ((y&1u)!=0u && !(direct && op==13u && f==7u)) { return false; }
            address(u,4u,false);
            let full=direct && (y&3u)==0u;
            if full && op==12u && f==1u {
                emit("mem[p>>2u]=");reg(g);emit("|(");reg(h);emit("<<16u);");
            } else if full && op==12u && f==0u && g!=4u && h!=4u {
                emit("let pair="); if !prefetched(u) {emit("mem[p>>2u]");} emit(";");
                reg(g);emit("=pair&65535u;");reg(h);emit("=pair>>16u;");
            } else if op==12u && f==1u {
                emit("m_w16a(p,");reg(g);emit(");m_w16a(p+2u,");reg(h);emit(");");
            } else if op==12u && f==0u && g!=4u && h!=4u {
                reg(g);emit("="); if !stack_arg(u,0u) {emit("m_r16a(p)");} emit(";");
                reg(h);emit("="); if !stack_arg(u,2u) {emit("m_r16a(p+2u)");} emit(";");
            } else if op==10u && f<=1u {
                reg(g);emit("=m_r16a(p);");reg(select(10u,13u,f==1u));emit("=m_r16a(p+2u);");
                advance(next); ended=true;
            } else if op==13u && f==7u {
                emit("let ti=m_r16(p);let tc=m_r16(p+2u);");
                emit("r4=(r4-2u)&65535u;m_w16a(ss_base+r4,s1);r4=(r4-2u)&65535u;m_w16a(ss_base+r4,(ip+");num(next);emit("u)&65535u);");
                emit("ip=ti;s1=tc;cs_base=tc<<4u;"); ended=true;
            } else { return false; }
        }
        case 15u: {
            if f==0u {
                emit("let v=r0*");reg(g);emit(";r0=v&65535u;r2=v>>16u;");
                flagOp=16u;needsCarry=false;flagStart=cursor;flagRec=nops;rw1|=1u;emit("flags=(flags&~2049u)|select(0u,2049u,r2!=0u);");flagEnd=cursor;
            } else if f==7u && seg>=2u {
                address(u,1u,false);
                emit("let a=bitcast<i32>((r2<<16u)|r0);let b=i32(m_r16(p)^32768u)-32768;let q=a/b;if(ea==65535u||b==0||q< -32768||q>32767||(a== -2147483648&&b== -1)");
                side_exit(); emit("r0=u32(q)&65535u;r2=u32(a-q*b)&65535u;");
            } else { return false; }
        }
        default: { return false; }
    }
    return true;
}

// The upper half of out holds block bodies until we know all entry points.
// Each span records the token range, entry PC and predicted successor PC.
var<workgroup> spans:array<vec4u,MAX_OPS>;

fn last_target() -> u32 {
    let pc=out[4u+5u*(nops-1u)]&0xfffffu;
    return ram[HEAT+0xa0000u+(pc&0x1ffffu)];
}

fn emit_body(id:u32) {
    let span=spans[id];
    spans[id].z=0u;
    let end=out[span.x];
    // A back edge to this entry can reuse its validation. Catch block
    // exits locally and reload direct operands on every iteration.
    let repeat=compact && span.z==span.w;
    if repeat {emit("{loop{switch 0u{default:");}
    emit("{");
    for(var i=end;i<span.y;i++){
        emit("let ahead");num(i-end);emit("=mem[(ss_base>>2u)+");num(out[i]);emit("u];");
    }
    for(var i=span.x+1u;i<end;i++){put(out[i]);}
    if repeat {
        emit("}if bail|(cs_base+ip!=");num(span.z);
        emit("u)|(ip>=0xfe00u)|((r4&1u)!=0u)|(blk_cyc+129u>tgt_cyc){break;}}break;}");
    }
}

fn dispatch() {
    // Reuse the scan masks as an entry index. A collision can only miss a pair.
    for(var i=0u;i<blocks;i++){masks[spans[i].z&16383u]=i;}
    cursor=4u+5u*MAX_OPS;
    emit("var bail=false;let label=tag>>20u;switch(label){");
    for(var i=0u;i<blocks;i++){
        let pc=spans[i].z;
        if pc==0u {continue;}
        let dst=spans[i].w;
        let j=masks[dst&16383u];
        emit("case ");num(i);
        records[R_CASES+cases]=i;
        cases++;
        if !compact && i!=j && j<blocks && dst!=0u && spans[j].z==dst &&
           min(ram[HEAT+dst]&0xffffffu,ram[HEAT+pc]&0xffffffu)>=ram[META]/6000u {
            // Both blocks retain their own entry. The inner switch catches
            // exits from the first block before checking the second one.
            records[R_CASES+cases-1u]=i|(j<<10u)|0x40000000u;
            emit("u,");num(j);emit("u:{if label==");num(i);emit("u{switch 0u {default:");
            emit_body(i);
            emit("}if bail|(cs_base+ip!=");num(dst);emit("u)|(ip>=0xfe00u)|((r4&1u)!=0u)|(blk_cyc+128u>tgt_cyc)|((atomicLoad(&mismatch[");
            num(j>>5u);emit("])&(1u<<");num(j&31u);emit("u))!=0u){break;}}");
            emit_body(j);
            emit("}");
        } else {emit("u:");emit_body(i);}
    }
    emit("default:{bail=true;}}if !bail {continue;}");
}

fn block(pc:u32) -> bool {
    bpDepth=0u; evenBP=false; slotId=0u; depth=0u; joinAt=0u; flagStart=0u;
    checked_ds=false; length=0u; cycles=0u; count=0u; ended=false;
    // Every bundle carries the dispatch ID of its block.
    let entry=blocks;
    let start=cursor;
    let firstOp=nops;
    var callInfo=0u;
    var callTarget=0u;
    canRead=!compact; loads=0u;
    put(0u); // End of body, followed by the list of RAM words.
    follow=0u;
    var joined=false;
    var inCall=false;
    var base=pc;
    var cycleLimit=128u;
    var returnPc=0u;
    var exitPc=0u;
    for (var k=0u;k<48u;k++) {
        let p=base+length;
        if p>=0xa0000u || nops>=MAX_OPS || (!inCall && !hot(p)) { break; }
        let freq=ram[HEAT+p];
        // A drop in visits suggests the previous branch usually exits.
        if k>0u && !inCall && exitPc==0u && (freq&0xffffffu)*2u<(ram[HEAT+pc]&0xffffffu) {
            exitPc=last_target();
        }
        // Occasional packet resumes can enter anywhere in a loop.
        // Split only at frequent targets or a saturated entry counter.
        let entries=min(255u,1u+(freq&0xffffffu)/10u);
        if !inCall && !joined && joinAt==0u && k>0u && (freq>>24u)>=entries { break; }
        let u=code[p];
        // A packet can resume mid-block. The compact interpreter stops at
        // rare instructions and guarded stores, so give them entry points.
        if compact && k>0u && joinAt==0u && (u.x&0x80040000u)!=0u { break; }
        let len=(u.z>>12u)&15u;
        let cost=(u.z>>20u)&63u;
        if length+len>512u || cycles+cost>cycleLimit || len==0u || cost==0u { break; }
        let saved=cursor;
        rw1=0u; rw2=0u; rw3=0u;
        emit("{");
        width8=(u.x&0x40000000u)!=0u;
        var ok=false;
        if (u.x>>31u)==0u {
            ok=standard(u,length+len,p);
        } else {
            ok=rare(u,length+len);
        }
        if !ok { cursor=saved; break; }
        // PUSH BP / MOV BP,SP makes BP-relative word loads predictable.
        if (u.x&0x800000ffu)==0x80000024u {
            evenBP=true;
            // A fused third PUSH comes after BP is set.
            bpDepth=depth-((u.x>>16u)&1u);
        } else if (u.x>>31u)==0u {
            if (!width8 && (((u.x>>4u)&15u)==5u || ((u.z>>4u)&15u)==5u)) || ((u.w>>3u)&15u)==5u {
                bpDepth=0u; evenBP=false;
            }
        } else if (u.x&15u)!=4u && (u.x&15u)!=15u {
            // Paired transfers preserve BP unless a load targets it.
            let pair=u.x&255u;
            let loadsBP=((u.x>>8u)&15u)==5u || ((u.x>>12u)&15u)==5u;
            if pair!=0x1cu && (pair!=0x0cu || loadsBP) {evenBP=false;}
        }
        emit("}");
        // Stop at ordinary stores, pushes, calls and paired stores.
        if (u.x>>31u)!=0u {
            let op=u.x&15u;
            if op==4u || op==6u || op==13u || (u.x&255u)==0x1cu {canRead=false;}
        } else if (u.x&0x40000u)!=0u {canRead=false;}
        let i=4u+5u*nops;
        out[i]=p|(entry<<20u);out[i+1u]=u.x;out[i+2u]=u.y;out[i+3u]=u.z;out[i+4u]=u.w;
        let r=R_OPS+5u*nops;
        records[r]=length|(cycles<<10u)|(count<<20u)|(u32(inCall)<<31u);
        records[r+1u]=rw1|(u32(ended)<<10u);
        records[r+2u]=rw2;
        records[r+3u]=rw3;
        records[r+4u]=0u;
        nops++;
        length+=len; cycles+=cost; count+=(u.z>>16u)&15u;
        joined=length==joinAt;
        // Consume only the instructions on this path. Skipped code stays eligible.
        if !inCall {
            masks[p>>5u]&=~(1u<<(p&31u));
            hits+=freq&0xffffffu;
        }
        if depth<bpDepth {bpDepth=0u;}
        // Follow one hot direct near call with known stack arguments.
        // Keep the callee eligible for other callers. Check the actual IP
        // for segment wrap and reserve a second block before entering it.
        let op=u.x&0x800000ffu;
        if !compact && !inCall && ended && (op==0x80000034u || op==0x80000006u) && depth>=4u &&
           (freq&0xffffffu)>=ram[META]/3000u && nops+16u<MAX_OPS {
            let targetPc=p+len+((u.y&65535u)^32768u)-32768u;
            if targetPc>=0x600u && targetPc<0x9fe00u && (ram[HEAT+targetPc]&0xffffffu)!=0u {
                cycleLimit=cycles+128u;
                emit("if((cs_base+ip!=");num(targetPc);emit("u)|(ip>=0xfe00u)|(blk_cyc+");num(cycleLimit);emit("u>tgt_cyc)){");account();emit("break;}");
                records[R_OPS+5u*(nops-1u)+1u]|=1u<<11u;
                callInfo=0x80000000u|(nops-1u)|(count<<10u)|(cycleLimit<<20u);
                callTarget=targetPc;
                flagStart=0u;
                returnPc=p+len;
                inCall=true;
                base=targetPc;
                ended=false;
                length=0u;
                continue;
            }
        }
        if follow!=0u {
            length=follow;
            follow=0u;joined=true;
        }
        if length==joinAt {
            // The common exit accounts for the full path. Subtract the skipped work.
            emit("}else{blk_cyc-=");num(cycles-joinCost);emit("u;tot_insts-=");num(count-joinCount);emit("u;}");
            let jr=R_OPS+5u*(nops-1u);
            records[jr+1u]|=1u<<12u;
            records[jr+4u]=(cycles-joinCost)|((count-joinCount)<<16u);
            joinAt=0u;
            flagStart=0u;
        }
        if ended || cycles>=cycleLimit { break; }
    }
    if length==0u && !inCall { cursor=start; return false; }

    let b=R_BLOCKS+8u*entry;
    records[b]=firstOp|((nops-firstOp)<<16u);
    records[b+1u]=pc;
    records[b+4u]=callInfo;
    records[b+5u]=callTarget;
    records[b+6u]=select(0u,0x80000000u|joinAt|(joinCost<<10u)|(joinCount<<20u),joinAt!=0u);
    if joinAt!=0u {
        emit("}else{");advance(joinAt);emit("blk_cyc+=");num(joinCost);emit("u;tot_insts+=");num(joinCount);emit("u;break;}");
    }
    if !ended { advance(length); }
    account();
    emit("break;}");
    if exitPc==0u {exitPc=last_target();}
    if exitPc==0u {exitPc=base+length;}
    if inCall && ended {exitPc=returnPc;}
    out[start]=cursor;
    for(var i=0u;i<loads;i++){put(preload[i]);}
    spans[entry]=vec4u(start,cursor,pc,exitPc);
    records[b+2u]=exitPc;
    records[b+3u]=length|(cycles<<10u)|(count<<20u)|(u32(ended)<<30u)|(u32(inCall)<<31u);
    records[b+7u]=pool|(loads<<16u);
    for(var i=0u;i<loads && R_LOADS+pool<R_WORDS;i++){records[R_LOADS+pool]=preload[i];pool++;}
    blocks++;
    return true;
}

// Score the cached blocks against the new profile. Hash collisions only
// lower a score. Execution still validates every block against the live cache.
var<workgroup> seen: array<u32, 1024>;
fn find_pipeline() -> u32 {
    let size=4u+5u*MAX_OPS;
    var best=0u;
    var score=ram[META]*select(55u,75u,compact)/100u;
    for(var slot=0u;slot<arrayLength(&tables)/size;slot++){
        let base=slot*size;
        let n=tables[base];
        var total=0u;
        var k=0u;
        while k<n {
            var valid=true;
            var weight=0u;
            loop {
                let i=base+4u+5u*k;
                let pc=tables[i]&0xfffffu;
                let u=code[pc];
                if any(u!=vec4u(tables[i+1u],tables[i+2u],tables[i+3u],tables[i+4u])) {valid=false;}
                let h=(pc*0x9e3779b9u)>>22u;
                let bit=1u<<(slot*8u+(pc&7u));
                if (seen[h]&bit)==0u {
                    weight+=ram[HEAT+pc]&0xffffffu;
                    seen[h]|=bit;
                }
                k++;
                if k>=n || tables[i+5u]>>20u!=tables[i]>>20u {break;}
            }
            if valid {total+=weight;}
        }
        if total>score {score=total;best=slot+1u;}
    }
    return best;
}

@compute @workgroup_size(1)
fn generate() {
    out[0]=0u;
    out[1]=0u;
    out[2]=0u;
    out[3]=0u;
    records[0]=R_VERSION;
    for (var i=1u;i<R_OPS;i++) {records[i]=0u;}
    compact=ram[META+1u]==1u;
    records[4]=u32(compact);
    if ram[META]<16384u {return;}
    if ram[META+1u]!=3u {out[2]=find_pipeline();}
    records[3]=out[2];
    if out[2]!=0u || ram[META]<select(100000u,32000u,compact) {return;}
    cursor=arrayLength(&out)/2u;
    // Addresses below 0600h and in the adapter/ROM space stay interpreted.
    for (var i=48u;i<20480u && nops<MAX_OPS;i++) {
        var mask=masks[i];
        while mask!=0u && nops<MAX_OPS {
            let pc=(i<<5u)+firstTrailingBit(mask);
            mask &= mask-1u;
            if !block(pc) { continue; }
            if compact && nops>100u {return;}
            mask=masks[i]&(~0u<<(pc&31u));
        }
    }
    let useful = nops>=8u && hits*100u>=ram[META]*select(55u,70u,compact);
    out[3]=u32(compact);
    if !useful || cursor>arrayLength(&out) {return;}
    dispatch();
    if cursor>arrayLength(&out)/2u {return;}
    // The last word advances only after the host successfully compiles the shader.
    let last = arrayLength(&tables) - 1u;
    let capacity = last / (4u + 5u * MAX_OPS);
    out[2] = 1u + tables[last] % capacity;
    out[0] = nops;
    out[1]=cursor;
    records[1]=nops;
    records[2]=blocks;
    records[3]=out[2];
    records[5]=cases;
    records[6]=pool;
    records[7]=cursor;
}


// Expand disjoint token ranges into one UTF-8 buffer. Neighboring ranges
// can share a word, so each lane sets only its own bytes in cleared storage.
@group(0) @binding(5) var<storage, read> dictionary: array<u32>;
@group(0) @binding(6) var<storage, read_write> text: array<atomic<u32>>;
var<workgroup> offsets: array<u32, 128>;

fn token_length(token: u32) -> u32 {
    if token < 0x80000000u { return dictionary[token + 1u] - dictionary[token]; }
    var value = token & 0x7fffffffu;
    var digits = 1u;
    while value >= 10u { value /= 10u; digits++; }
    return digits;
}

fn write_char(pos: u32, ch: u32) {
    atomicOr(&text[pos >> 2u], ch << ((pos & 3u) * 8u));
}

@compute @workgroup_size(128)
fn expand(@builtin(local_invocation_index) lane: u32) {
    let first = 4u + 5u * MAX_OPS;
    let end = select(first, out[1], out[0] != 0u && out[1] <= arrayLength(&out));
    let span = (end - first + 127u) / 128u;
    let start = first + lane * span;
    let stop = min(start + span, end);
    var bytes = 0u;
    for (var i = start; i < stop; i++) { bytes += token_length(out[i]); }
    offsets[lane] = bytes;
    workgroupBarrier();
    if lane == 0u {
        var pos = 4u;
        for (var i = 0u; i < 128u; i++) {
            let n = offsets[i];
            offsets[i] = pos;
            pos += n;
        }
        atomicStore(&text[0], pos - 4u);
    }
    workgroupBarrier();
    var pos = offsets[lane];
    if pos + bytes > arrayLength(&text) * 4u { return; }
    for (var i = start; i < stop; i++) {
        let token = out[i];
        if token < 0x80000000u {
            for (var j = dictionary[token]; j < dictionary[token + 1u]; j++) {
                write_char(pos, dictionary[j]);
                pos++;
            }
        } else {
            var value = token & 0x7fffffffu;
            pos += token_length(token);
            var digit = pos;
            loop {
                digit--;
                write_char(digit, 48u + value % 10u);
                value /= 10u;
                if value == 0u { break; }
            }
        }
    }
}
