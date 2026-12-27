#include "JitFastExec.h"

#include "Generated/FastExec.h"

#include <eacp/Core/Platform/Platform.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace PcShader
{
namespace
{
namespace Gen = Generated::FastExec;
using namespace eacp::GPU;
using Wgsl::wgslDiv;
using Wgsl::wgslShl;
using Wgsl::wgslShr;
using State = Gen::Layout::PcState;

// Whether the label switch is recorded as a tree of ifs: on Linux (Vulkan) as
// the generated kernels decide (Wgsl::switchTree), a switch on Metal and
// D3D12, unless PCSHADER_JIT_SWITCH_TREE says 0 or 1.
bool labelSwitchAsTree(const std::vector<JitCase>& cases)
{
#if defined(_MSC_VER)
#pragma warning(suppress : 4996) // getenv
#endif
    const char* value = std::getenv("PCSHADER_JIT_SWITCH_TREE");

    if (value != nullptr && *value != '\0')
        return std::strcmp(value, "0") != 0;

    if (!eacp::Platform::isLinux())
        return false;

    auto values = std::size_t {0};

    for (auto& entry: cases)
        values += entry.paired ? 2 : 1;

    return Wgsl::switchTree(unsigned(values));
}

// The translated fast_main with `program`'s blocks at TRANSLATED_BLOCKS. The
// comments name the translate.wgsl function each part mirrors.
template <bool COMPACT>
class JitFastExec final : public Gen::FastExecVariant<true, COMPACT>
{
    using Base = Gen::FastExecVariant<true, COMPACT>;
    using Scope = typename Base::TranslatedBlocksScope;

public:
    explicit JitFastExec(const JitProgram& programToUse)
        : Base(Base::Entry::FastMain, typename Base::DeferCompile {})
        , program(&programToUse)
    {
        this->compile();
        program = nullptr;
    }

    // Set when the records ask for something the builder cannot write.
    std::string failure;

protected:
    void translatedBlocks(Scope& scopeToUse) override
    {
        s = &scopeToUse;
        auto bailVar = this->var(false);
        bail = &bailVar;
        auto label = this->var(s->tag.get() >> 20u);

        if (labelSwitchAsTree(program->cases))
            labelTree(label);
        else
            labelSwitch(label);

        this->ifThen(!bail->get(), [this] { this->continueLoop(); });
        bail = nullptr;
        s = nullptr;
    }

private:
    using Slot = std::unique_ptr<Var<UInt>>;

    struct OpState
    {
        const JitOp* op = nullptr;
        bool width8 = false;
        unsigned next = 0;
        unsigned pushes = 0;
        unsigned pops = 0;
        bool ended = false;
        Slot ea, p;
    };

    // The `let`s and `var`s a block's ops share: savedN and aheadN.
    struct BlockState
    {
        std::map<unsigned, Slot> saved;
        std::vector<Slot> ahead;
    };

    const JitProgram* program = nullptr;
    Scope* s = nullptr;
    Var<Bool>* bail = nullptr;
    BlockState* blockState = nullptr;

    void fail(const std::string& why)
    {
        if (failure.empty())
            failure = why;
    }

    UInt u(unsigned value) { return this->unsignedInteger(value); }

    Slot keep(const UInt& value) { return Slot(new Var<UInt>(this->var(value))); }

    // A one-trip loop: WGSL's breakable `switch 0u {default: ...}` (and a
    // case of the label switch), left with breakLoop. A body that ends with
    // its own breakLoop (every block body does) gets no second one.
    template <typename Body>
    void breakable(Body&& body, bool bodyBreaks)
    {
        this->loop(this->wgslBool(true),
                   [&]
                   {
                       body();

                       if (!bodyBreaks)
                           this->breakLoop();
                   });
    }

    // ---- dispatch() ------------------------------------------------------

    // The cases as a switch.
    void labelSwitch(Var<UInt>& label)
    {
        auto cases = SwitchCases {};

        for (auto& entry: program->cases)
        {
            if (entry.paired)
                cases.add(eacp::GPU::caseOf({std::int64_t(entry.block), std::int64_t(entry.pairedBlock)},
                                            [this, entry, &label] { pairCase(entry, label.get()); }));
            else
                cases.add(eacp::GPU::caseOf(std::int64_t(entry.block), [this, entry] { singleCase(entry.block); }));
        }

        cases.add(eacp::GPU::defaultCase([this] { *bail = true; }));
        this->switchOn(label.get(), cases);
    }

    static constexpr auto noCase = std::size_t(-1);

    // Labels from `first` up to the next segment's run `clause`: an index
    // into program->cases, or noCase for the default.
    struct Segment
    {
        std::uint32_t first = 0;
        std::size_t clause = noCase;
    };

    // The cases as a balanced tree of ifs, as the generated kernels lower
    // theirs (translate.py if_tree_lines). A case's body is inside a one-trip
    // loop, so its breaks stay within it here as they do in a switch. A pair
    // whose blocks are not neighbours is reached from two leaves: those only
    // set its number, and a second tree over the numbers records it once.
    void labelTree(Var<UInt>& label)
    {
        auto clauses = std::map<std::uint32_t, std::size_t> {};

        for (std::size_t i = 0; i < program->cases.size(); ++i)
        {
            auto& entry = program->cases[i];
            clauses.emplace(entry.block, i);

            if (entry.paired)
                clauses.emplace(entry.pairedBlock, i);
        }

        auto segments = std::vector<Segment> {};
        auto next = std::uint32_t {0};
        auto add = [&](std::uint32_t first, std::size_t clause)
        {
            if (segments.empty() || segments.back().clause != clause)
                segments.push_back({first, clause});
        };

        for (auto [value, clause]: clauses)
        {
            if (value > next)
                add(next, noCase);

            add(value, clause);
            next = value + 1;
        }

        add(next, noCase);

        auto leaves = std::map<std::size_t, unsigned> {};

        for (auto& segment: segments)
            ++leaves[segment.clause];

        auto numbers = std::map<std::size_t, unsigned> {};
        auto shared = std::vector<Segment> {{0, noCase}};

        for (auto [clause, count]: leaves)
        {
            if (clause == noCase || count == 1)
                continue;

            auto number = unsigned(shared.size());
            numbers.emplace(clause, number);
            shared.push_back({number, clause});
        }

        auto runCase = [&](std::size_t clause)
        {
            auto entry = program->cases[clause];

            if (entry.paired)
                pairCase(entry, label.get());
            else
                singleCase(entry.block);
        };

        auto clauseNumber = this->var(u(0));

        ifTree(label,
               segments,
               0,
               segments.size(),
               [&](std::size_t clause)
               {
                   if (clause == noCase)
                       *bail = true;
                   else if (auto number = numbers.find(clause); number != numbers.end())
                       clauseNumber = u(number->second);
                   else
                       runCase(clause);
               });

        if (numbers.empty())
            return;

        this->ifThen(clauseNumber.get() != 0u,
                     [&] { ifTree(clauseNumber, shared, 1, shared.size(), runCase); });
    }

    // Runs leaf(clause) of the one of segments [begin, end) that holds
    // `selector`, which must be in one of them.
    template <typename Leaf>
    void ifTree(Var<UInt>& selector,
                const std::vector<Segment>& segments,
                std::size_t begin,
                std::size_t end,
                const Leaf& leaf)
    {
        if (end - begin == 1)
        {
            leaf(segments[begin].clause);
            return;
        }

        auto middle = begin + (end - begin) / 2;
        this->ifThen(
            selector.get() < segments[middle].first,
            [&] { ifTree(selector, segments, begin, middle, leaf); },
            [&] { ifTree(selector, segments, middle, end, leaf); });
    }

    void singleCase(unsigned i)
    {
        auto& block = program->blocks[i];
        // emit_body: a back edge to the entry reuses its validation.
        auto repeat = program->compact && block.entry == block.successor;

        if (!repeat)
        {
            breakable([&] { body(i); }, true);
            return;
        }

        // `{loop{switch 0u{default:BODY}if bail|..{break;}}break;}`
        breakable(
            [&]
            {
                this->loop(this->wgslBool(true),
                           [&]
                           {
                               breakable([&] { body(i); }, true);
                               auto leave = bail->get() || (s->cs_base.get() + s->ip.get() != block.entry)
                                            || (s->ip.get() >= 0xFE00u) || ((s->r4.get() & 1u) != 0u)
                                            || (s->blk_cyc.get() + 129u > s->tgt_cyc.get());
                               this->ifThen(leave, [this] { this->breakLoop(); });
                           });
            },
            false);
    }

    // Both blocks keep their own entry; the inner one-trip loop catches the
    // first block's exits before the second is checked.
    void pairCase(const JitCase& entry, const UInt& label)
    {
        auto i = entry.block, j = entry.pairedBlock;
        auto dst = program->blocks[i].successor;

        breakable(
            [&]
            {
                this->ifThen(label == i,
                             [&]
                             {
                                 breakable([&] { body(i); }, true);
                                 auto leave = bail->get() || (s->cs_base.get() + s->ip.get() != dst)
                                              || (s->ip.get() >= 0xFE00u) || ((s->r4.get() & 1u) != 0u)
                                              || (s->blk_cyc.get() + 128u > s->tgt_cyc.get())
                                              || ((s->mismatch.load(u(j >> 5)) & (1u << (j & 31u))) != 0u);
                                 this->ifThen(leave, [this] { this->breakLoop(); });
                             });
                body(j);
            },
            true);
    }

    // ---- emit_body() and block() ------------------------------------------

    void body(unsigned i)
    {
        auto& block = program->blocks[i];
        auto state = BlockState {};
        auto* outer = blockState;
        blockState = &state;

        for (auto word: block.preloads)
            state.ahead.push_back(keep(this->mem[(s->ss_base >> 2u) + word]));

        auto first = block.firstOp, end = block.firstOp + block.opCount;
        emitOps(block, first, end, true);
        blockState = outer;
    }

    // Ops [k, end) of `block`; `last` when `end` is the block's end, where the
    // block's exit follows.
    void emitOps(const JitBlock& block, unsigned k, unsigned end, bool last)
    {
        for (; k < end; ++k)
        {
            auto& op = program->table[k];
            auto join = std::optional<Bool> {};

            if (!emitOp(op, join))
                return;

            if (join)
            {
                // `}if(!eval_cc(..)){ {` : the following ops up to the join
                // run when the branch falls through.
                auto close = k + 1;

                while (close < end && !program->table[close].joinCloses())
                    ++close;

                if (close < end)
                {
                    auto& closing = program->table[close];
                    this->ifThen(
                        *join,
                        [&] { emitOps(block, k + 1, close + 1, false); },
                        [&]
                        {
                            s->blk_cyc = s->blk_cyc.get() - closing.joinCycles();
                            s->tot_insts = s->tot_insts.get() - closing.joinCount();
                        });
                    k = close;
                    continue;
                }

                if (!last || !block.openJoin)
                {
                    fail("a join that never closes");
                    return;
                }

                this->ifThen(
                    *join,
                    [&] { emitOps(block, k + 1, end, false); },
                    [&]
                    {
                        advance(block.joinAt);
                        account(block.joinCost, block.joinCount);
                        this->breakLoop();
                    });
                blockExit(block);
                return;
            }

            if (op.callFollows())
            {
                // block(): the inlined call's guard after the CALL.
                auto leave = (s->cs_base.get() + s->ip.get() != block.callTarget) || (s->ip.get() >= 0xFE00u)
                             || (s->blk_cyc.get() + block.callCycleLimit > s->tgt_cyc.get());
                this->ifThen(leave,
                             [&]
                             {
                                 account(block.callCycleLimit - 128u, block.callCount);
                                 this->breakLoop();
                             });
            }
        }

        if (last)
            blockExit(block);
    }

    void blockExit(const JitBlock& block)
    {
        if (!block.ended)
            advance(block.length);

        account(block.cycles, block.count);
        this->breakLoop();
    }

    // One op's `{...}`: false when the builder cannot write it. A joined
    // branch leaves its condition in `join`.
    bool emitOp(const JitOp& op, std::optional<Bool>& join)
    {
        auto o = OpState {};
        o.op = &op;
        o.width8 = (op.x & 0x40000000u) != 0;
        o.next = op.length() + ((op.z >> 12) & 15u);

        auto ok = (op.x >> 31) == 0 ? standard(o, join) : rare(o);

        if (!ok)
        {
            fail("op at " + std::to_string(op.pc) + " (micro-op " + std::to_string(op.x) + ") is not one translate.wgsl emits");
            return false;
        }

        if (!join && o.ended != op.ended())
        {
            fail("op at " + std::to_string(op.pc) + " ends differently from its record");
            return false;
        }

        return true;
    }

    // ---- Registers and accounting -----------------------------------------

    Var<UInt>* regVar(unsigned i)
    {
        switch (i)
        {
            case 0: return &s->r0;
            case 1: return &s->r1;
            case 2: return &s->r2;
            case 3: return &s->r3;
            case 4: return &s->r4;
            case 5: return &s->r5;
            case 6: return &s->r6;
            case 7: return &s->r7;
            case 9: return &s->r9;
            case 10: return &s->s0;
            case 11: return &s->s1;
            case 12: return &s->s2;
            case 13: return &s->s3;
            case 14: return &s->ip;
            default: break;
        }

        fail("register " + std::to_string(i) + " written");
        return &s->r9;
    }

    // reg()
    UInt reg(unsigned i)
    {
        if (i == 8)
            return u(0);

        return regVar(i)->get();
    }

    // value()
    UInt value(const OpState& o, unsigned i)
    {
        if (o.width8 && i < 8)
            return i >= 4 ? reg(i & 3u) >> 8u : reg(i & 3u) & 255u;

        return reg(i);
    }

    // dest() ... finish()
    void assign(const OpState& o, unsigned i, const UInt& v)
    {
        if (o.width8 && i < 8)
        {
            auto& r = *regVar(i & 3u);

            if (i >= 4)
                r = (r.get() & 255u) | (v << 8u);
            else
                r = (r.get() & 65280u) | v;

            return;
        }

        *regVar(i) = v;
    }

    void account(unsigned cycles, unsigned count)
    {
        s->blk_cyc = s->blk_cyc.get() + cycles;
        s->tot_insts = s->tot_insts.get() + count;
    }

    void advance(unsigned delta) { s->ip = (s->ip.get() + (delta & 65535u)) & 65535u; }

    // `if(COND` side_exit()
    void sideExit(const OpState& o, const Bool& condition)
    {
        this->ifThen(condition,
                     [&]
                     {
                         advance(o.op->length());
                         account(o.op->cycles(), o.op->count());
                         *bail = true;
                         this->breakLoop();
                     });
    }

    // ---- Operands ---------------------------------------------------------

    // guard_push()
    void guardPush(const OpState& o, unsigned n)
    {
        if (!COMPACT || n == 0)
            return;

        if (!o.op->pushGuard())
            fail("push guard missing from the record");

        auto r4 = s->r4.get();
        sideExit(o,
                 (r4 < n) || s->stk_bad(s->ss_base + r4 - n, s->safe_stk_pg, s->safe_stk_min.get())
                     || (((s->ss_base + r4 - 1u) >> 12u) != s->safe_stk_pg));
    }

    // push(): `}let savedN=...;{r4=(r4-2u)&65535u;m_w16a(ss_base+r4,savedN);`
    void push(OpState& o, unsigned i, unsigned next)
    {
        auto id = o.op->firstSlot() + o.pushes++;

        if (o.pushes > o.op->pushes())
            fail("more pushes than the record has");

        auto valueToSave = i == 14 ? (s->ip.get() + next) & 65535u : reg(i);
        auto& slot = blockState->saved[id];
        slot = keep(valueToSave);
        s->r4 = (s->r4.get() - 2u) & 65535u;
        s->m_w16a(s->ss_base + s->r4.get(), slot->get());
    }

    // pop()
    void pop(OpState& o, unsigned i)
    {
        auto k = o.pops++;

        if (k >= o.op->pops())
            fail("more pops than the record has");

        auto entry = o.op->popEntry(k);
        auto& target = i == 14 ? s->ip : *regVar(i);

        if ((entry & 0x100u) != 0)
            target = savedSlot(entry & 255u);
        else
            target = s->m_r16a(s->ss_base + s->r4.get());

        s->r4 = (s->r4.get() + 2u) & 65535u;
    }

    UInt savedSlot(unsigned id)
    {
        auto found = blockState->saved.find(id);

        if (found == blockState->saved.end() || !found->second)
        {
            fail("saved" + std::to_string(id) + " used before it is saved");
            return u(0);
        }

        return found->second->get();
    }

    // stack_arg(): the saved slot a word at +0 or +2 names, if any.
    std::optional<UInt> stackArg(const OpState& o, unsigned k)
    {
        auto entry = o.op->stackArg(k);

        if ((entry & 0x100u) == 0)
            return std::nullopt;

        return savedSlot(entry & 255u);
    }

    UInt ahead(const OpState& o)
    {
        auto id = o.op->aheadId();

        if (id >= blockState->ahead.size())
        {
            fail("ahead" + std::to_string(id) + " is not preloaded");
            return u(0);
        }

        return blockState->ahead[id]->get();
    }

    // address()
    void address(OpState& o, unsigned size, bool load)
    {
        auto x = o.op->x, y = o.op->y, z = o.op->z;
        auto segment = (x >> 26) & 3u;
        auto guard = o.op->segmentGuard();

        if (guard == 1)
        {
            auto s3 = s->s3.get();
            auto condition = s3 > 0x9000u;

            if (load)
                condition = condition && ((s3 < 0xC000u) || (s3 > 0xF000u));

            sideExit(o, condition);
        }
        else if (guard == 2)
        {
            sideExit(o, s->s3.get() != s->s2.get());
        }

        if (size != 0 && segment == 0)
            sideExit(o, s->s0.get() > 0x9000u);

        auto b = (x >> 28) & 3u;
        auto i = z & 3u;
        auto sum = u(y & 65535u);

        if (i == 2)
            sum = s->r7.get() + sum;
        if (i == 1)
            sum = s->r6.get() + sum;
        if (b == 2)
            sum = s->r5.get() + sum;
        if (b == 1)
            sum = s->r3.get() + sum;

        o.ea = keep(sum & 65535u);

        if (size == 0)
            return;

        auto ea = o.ea->get();

        if (o.op->alignGuard())
        {
            if (size == 4)
                sideExit(o, (ea > 65532u) || ((ea & 1u) != 0u));
            else
                sideExit(o, (ea & 3u) == 3u);
        }

        if (guard == 1)
            o.p = keep((s->s3.get() << 4u) + o.ea->get());
        else if (segment >= 2)
            o.p = keep(s->ss_base + o.ea->get());
        else
            o.p = keep((s->s0.get() << 4u) + o.ea->get());
    }

    UInt p(const OpState& o)
    {
        if (!o.p)
        {
            fail("no address");
            return u(0);
        }

        return o.p->get();
    }

    // expr()
    UInt expr(const OpState& o, unsigned op, const UInt& a, const UInt& b, unsigned mask)
    {
        if (op == 8)
            return b;

        if (op == 9)
        {
            if (!o.ea)
            {
                fail("LEA without an address");
                return u(0);
            }

            return o.ea->get();
        }

        auto v = UInt {};

        switch (op)
        {
            case 0: v = a + b; break;
            case 1: v = a | b; break;
            case 2: v = a + b + (s->flags.get() & 1u); break;
            case 3: v = a - b - (s->flags.get() & 1u); break;
            case 4: v = a & b; break;
            case 6: v = a ^ b; break;
            case 10: v = a << (b & 31u); break;
            case 11: v = a >> (b & 31u); break;
            default: v = a - b; break;
        }

        return v & mask;
    }

    // ---- standard() -------------------------------------------------------

    bool standard(OpState& o, std::optional<Bool>& join)
    {
        auto& rec = *o.op;
        auto x = rec.x, y = rec.y, z = rec.z, w = rec.w;
        auto op = x & 15u, d = (x >> 4) & 15u;
        auto fm = (x >> 24) & 3u;
        auto size = o.width8 ? 1u : 2u;
        auto mask = o.width8 ? 255u : 65535u;
        auto imm = (x & 65536u) != 0;

        if (op >= 10 && !imm)
            sideExit(o, (s->r1.get() & 31u) >= size * 8u);

        auto split = size == 2 && (y & 3u) == 3u && (x & 0x30000000u) == 0 && (z & 3u) == 0;
        auto codeStore = x == 0x44058898u && (z & 0xC0000FF3u) == 0x40000980u;

        if (codeStore)
        {
            sideExit(o,
                     (s->cs_base.get() > 0x90000u)
                         || (s->m_r8(s->cs_base.get() + (y & 65535u)) != ((w >> 16) & 255u)));
        }
        else if ((x & 0x60000u) != 0)
        {
            if (((x >> 26) & 3u) < 2u && ((x & 0x40000u) != 0 || ((x >> 26) & 3u) == 1u))
                return false;
            if (split && ((y & 65535u) == 65535u || (COMPACT && (x & 0x40000u) != 0)))
                return false;

            address(o, size, (x & 0x40000u) == 0);

            if (COMPACT && (x & 0x40000u) != 0)
                sideExit(o, s->stk_bad(p(o), s->safe_stk_pg, s->safe_stk_min.get()) && s->is_code_range(p(o), u(size)));
        }
        else if (op == 9)
        {
            address(o, 0, false);
        }

        if ((x & 0x20000u) != 0)
        {
            auto i = (z >> 4) & 15u;

            if (i == 8 || i > 9)
                return false;

            auto loaded = UInt {};

            if (o.width8)
                loaded = s->m_r8(p(o));
            else if (split)
                loaded = s->m_r16(p(o));
            else if (rec.prefetched())
                loaded = (y & 2u) == 0 ? ahead(o) & 65535u : ahead(o) >> 16u;
            else if (auto arg = stackArg(o, 0))
                loaded = *arg;
            else
                loaded = s->m_r16a(p(o));

            assign(o, i, loaded);
        }

        if (d != 8 || fm != 0)
        {
            auto a = keep(value(o, (x >> 8) & 15u));
            auto b = keep(imm ? u(((z & 0x40000000u) != 0 ? w >> 16 : y) & mask) : value(o, (x >> 12) & 15u));
            auto v = keep(expr(o, op, a->get(), b->get(), mask));

            if (d != 8)
                assign(o, d, v->get());

            if (fm != 0)
                flagWrite(rec, op, mask, fm, *a, *b, *v);
        }

        if (((w >> 3) & 15u) < 8)
        {
            auto a = keep(reg((w >> 7) & 15u));
            auto b = keep((w & 32768u) != 0 ? u(w >> 16) : reg((w >> 11) & 15u));
            *regVar((w >> 3) & 7u) = expr(o, w & 7u, a->get(), b->get(), 65535u);
        }

        if ((x & 0x40000u) != 0 && !codeStore)
        {
            auto stored = value(o, (z >> 8) & 15u);

            if (o.width8)
                s->m_w8(p(o), stored);
            else if (split)
                s->m_w16(p(o), stored);
            else
                s->m_w16a(p(o), stored);
        }

        if ((x & 0x80000u) != 0)
        {
            auto destPc = rec.length() + (y >> 16);
            auto cc = rec.liveCondition() ? (this->uops[u(rec.pc * 4u)] >> 20u) & 15u : u((x >> 20) & 15u);
            auto kind = rec.branch();

            if (kind == 3)
            {
                join = !s->eval_cc(cc, s->flags.get());
                return true;
            }

            if (kind != 1 && kind != 2)
                return false;

            auto taken = kind == 1 ? s->eval_cc(cc, s->flags.get()) : !s->eval_cc(cc, s->flags.get());
            auto cycles = rec.cycles() + ((z >> 20) & 63u);
            auto count = rec.count() + ((z >> 16) & 15u);
            auto target = kind == 2 ? o.next : destPc;
            this->ifThen(taken,
                         [&]
                         {
                             advance(target);
                             account(cycles, count);
                             this->breakLoop();
                         });
        }
        else if ((z >> 31) != 0)
        {
            advance(rec.length() + (y >> 16));
            o.ended = true;
        }

        // An even immediate stack adjustment preserves alignment, but loses saved slots.
        if (!o.ended
            && ((!o.width8 && (d == 4 || ((x & 0x20000u) != 0 && ((z >> 4) & 15u) == 4u)))
                || ((w >> 3) & 15u) == 4u))
        {
            auto evenAdjust = (x & 0x20000u) == 0 && imm && (op == 0 || op == 5) && ((x >> 8) & 15u) == 4u && d == 4
                              && ((((z & 0x40000000u) != 0 ? w >> 16 : y)) & 1u) == 0 && ((w >> 3) & 15u) != 4u;

            if (!evenAdjust)
            {
                advance(o.next);
                o.ended = true;
            }
        }

        return true;
    }

    // The flag write of an ALU op as the records left it (discard_flags()).
    void flagWrite(const JitOp& rec, unsigned op, unsigned mask, unsigned fm,
                   const Var<UInt>& a, const Var<UInt>& b, const Var<UInt>& v)
    {
        auto& flags = s->flags;

        switch (rec.flagFate())
        {
            case 1:
            {
                auto write = [&]
                {
                    flags = s->alu_flags(u(op), a.get(), b.get(), v.get(), flags.get() & 1u, u(mask),
                                         u((mask + 1) / 2), u(fm), flags.get());
                };

                if (op >= 10)
                    this->ifThen((b.get() & 31u) != 0u, write);
                else
                    write();
                break;
            }
            case 2: break;
            case 3: flags = (flags.get() & ~1u) | select(v.get() < a.get(), 1u, 0u); break;
            case 4: flags = (flags.get() & ~1u) | select(a.get() < b.get(), 1u, 0u); break;
            case 5: flags = flags.get() & ~1u; break;
            default: fail("flag write without a fate"); break;
        }
    }

    // ---- rare() -----------------------------------------------------------

    bool rare(OpState& o)
    {
        auto& rec = *o.op;
        auto x = rec.x, y = rec.y;
        auto op = x & 15u, f = (x >> 4) & 15u, g = (x >> 8) & 15u, h = (x >> 12) & 15u;
        auto seg = (x >> 26) & 3u;
        auto next = o.next;

        switch (op)
        {
            case 0:
            {
                if (COMPACT && (f == 7 || f == 3) && g <= 1 && seg == 3)
                {
                    auto sz = 1u + g;
                    auto n = Slot {};

                    if (f == 3)
                    {
                        n = keep(s->r1.get());
                        sideExit(o, (n->get() == 0u) || (n->get() > 256u)
                                        || (s->blk_cyc.get() + rec.cycles() + n->get() * 3u >= s->tgt_cyc.get()));
                    }
                    else
                    {
                        n = keep(u(1));
                    }

                    auto src = keep((s->s3.get() << 4u) + s->r6.get());
                    auto dst = keep((s->s0.get() << 4u) + s->r7.get());
                    auto nb = keep(n->get() * sz);
                    sideExit(o, ((s->flags.get() & Gen::F_DF) != 0u) || (s->r6.get() + nb->get() > 65536u)
                                    || (s->r7.get() + nb->get() > 65536u) || (src->get() + nb->get() > 0xA0000u)
                                    || (dst->get() + nb->get() > 0xA0000u) || s->is_code_range(dst->get(), nb->get()));

                    if (f == 3)
                    {
                        s->copy_ram(src->get(), dst->get(), nb->get(), u(sz));
                        s->blk_cyc = s->blk_cyc.get() + (n->get() * 3u - 4u);
                        s->tot_insts = s->tot_insts.get() + (n->get() - 1u);
                        s->r1 = u(0);
                        advance(next);
                        o.ended = true;
                    }
                    else if (sz == 1)
                    {
                        s->m_w8(dst->get(), s->m_r8(src->get()));
                    }
                    else
                    {
                        s->m_w16(dst->get(), s->m_r16(src->get()));
                    }

                    s->r6 = (s->r6.get() + nb->get()) & 65535u;
                    s->r7 = (s->r7.get() + nb->get()) & 65535u;
                    return true;
                }

                // Sequencer data port with an active planar map mask.
                if (f != 4 || g != 0)
                    return false;

                sideExit(o, (s->r2.get() != 0x3C5u) || (this->st[State::vga_seq_idx] != 2u)
                                || (s->w_pit.get().vga_mode != 2u));
                this->write(this->st, State::vga_sr + 2u, s->r0.get() & 255u);
                s->w_pit.set(&Gen::PitState::vga_mm32, s->plane_mask(s->r0.get()));
                return true;
            }
            case 3:
            {
                // Arithmetic shift with dead flags.
                if (o.width8 || ((x >> 24) & 3u) != 0 || f == 4)
                    return false;

                auto n = keep((x & 65536u) != 0 ? u(y & 31u) : s->r1.get() & 31u);
                sideExit(o, n->get() >= 16u);
                auto& r = *regVar(f);
                r = toUInt(wgslShr(wgslShr(toInt(r.get() << 16u), u(16)), n->get())) & 65535u;
                return true;
            }
            case 4:
            {
                if (g == 4 || (f == 1 && (h == 4 || h >= 14)))
                    return false;

                if (f == 2)
                {
                    guardPush(o, (x & 65536u) != 0 ? 4u : 2u);
                    push(o, 5, 0);
                    s->r5 = s->r4.get();

                    if ((x & 65536u) != 0)
                        push(o, g, 0);
                }
                else if (f <= 3 && g < 14)
                {
                    guardPush(o, f == 1 || f == 3 ? 4u : 2u);
                    push(o, g, 0);

                    if (f == 1)
                        push(o, h, 0);

                    if (f == 3)
                    {
                        push(o, 14, next);
                        advance(next + y);
                        o.ended = true;
                    }
                }
                else
                {
                    return false;
                }

                return true;
            }
            case 5:
            {
                if (f > 1 || g >= 8 || h >= 8 || g == 4 || h == 4)
                    return false;

                pop(o, g);

                if (f == 1)
                    pop(o, h);

                return true;
            }
            case 6:
            {
                guardPush(o, f == 0 ? 2u : f == 1 ? 4u : 0u);

                if (f == 0)
                {
                    push(o, 14, next);
                    advance(next + y);
                }
                else
                {
                    if (f == 1)
                    {
                        push(o, 11, 0);
                        push(o, 14, next);
                    }

                    s->ip = u(y & 65535u);
                    s->s1 = u(y >> 16);
                    s->cs_base = s->s1.get() << 4u;
                }

                o.ended = true;
                return true;
            }
            case 7:
            {
                if ((f & 4u) != 0)
                {
                    sideExit(o, (s->r5.get() & 1u) != 0u);
                    s->r4 = s->r5.get();
                }

                if ((f & 2u) != 0)
                    pop(o, 5);

                pop(o, 14);

                if ((f & 1u) != 0)
                {
                    pop(o, 11);
                    s->cs_base = s->s1.get() << 4u;
                }

                if ((y & 65535u) != 0)
                    s->r4 = (s->r4.get() + (y & 65535u)) & 65535u;

                o.ended = true;
                return true;
            }
            case 8:
            {
                if (COMPACT && f == 0 && g != 4)
                {
                    auto tmp = keep(s->r0.get());
                    s->r0 = reg(g);
                    *regVar(g) = tmp->get();
                }
                else if (f == 2)
                {
                    s->r2 = select(s->r0.get() >= 32768u, 65535u, 0u);
                }
                else if (f == 3 && g != 4)
                {
                    *regVar(g) = reg(h + 10);
                }
                else if (f == 4)
                {
                    *regVar(h != 0 ? 13u : 10u) = reg(g);
                    o.ended = h != 0;

                    if (o.ended)
                        advance(next);
                }
                else
                {
                    return false;
                }

                return true;
            }
            case 9:
            {
                if (!COMPACT)
                    return false;

                if (f == 0)
                    s->r1 = (s->r1.get() - 1u) & 65535u;

                auto target = (rec.length() + (y >> 16)) & 65535u;
                auto taken = f == 0 ? s->r1.get() != 0u : s->r1.get() == 0u;
                s->ip = (s->ip.get() + select(taken, target, next)) & 65535u;
                o.ended = true;
                return true;
            }
            case 10:
            case 12:
            case 13: return rareMemory(o);
            case 15:
            {
                if (f == 0)
                {
                    auto v = keep(s->r0.get() * reg(g));
                    s->r0 = v->get() & 65535u;
                    s->r2 = v->get() >> 16u;

                    switch (rec.flagFate())
                    {
                        case 1:
                            s->flags = (s->flags.get() & ~2049u) | select(s->r2.get() != 0u, 2049u, 0u);
                            break;
                        case 2: break;
                        case 5: s->flags = s->flags.get() & ~1u; break;
                        default: fail("MUL flag fate " + std::to_string(rec.flagFate())); break;
                    }

                    return true;
                }

                if (f == 7 && seg >= 2)
                {
                    address(o, 1, false);
                    auto a = std::unique_ptr<Var<Int>>(
                        new Var<Int>(this->var(toInt((s->r2.get() << 16u) | s->r0.get()))));
                    auto b = std::unique_ptr<Var<Int>>(
                        new Var<Int>(this->var(toInt(s->m_r16(p(o)) ^ 32768u) - 32768)));
                    auto q = std::unique_ptr<Var<Int>>(new Var<Int>(this->var(wgslDiv(a->get(), b->get()))));
                    sideExit(o, (o.ea->get() == 65535u) || (b->get() == 0) || (q->get() < -32768)
                                    || (q->get() > 32767)
                                    || ((a->get() == (-2147483647 - 1)) && (b->get() == -1)));
                    s->r0 = toUInt(q->get()) & 65535u;
                    s->r2 = toUInt(a->get() - q->get() * b->get()) & 65535u;
                    return true;
                }

                return false;
            }
            default: return false;
        }
    }

    // rare() cases 10, 12 and 13: segment loads, pairs and PUSH/CALL [mem].
    bool rareMemory(OpState& o)
    {
        auto& rec = *o.op;
        auto x = rec.x, y = rec.y, z = rec.z;
        auto op = x & 15u, f = (x >> 4) & 15u, g = (x >> 8) & 15u, h = (x >> 12) & 15u;
        auto seg = (x >> 26) & 3u;

        if (COMPACT && op == 12 && f == 1)
            return false;

        if (op == 13 && (f == 6 || f == 7))
            guardPush(o, f == 7 ? 4u : 2u);

        if (seg < 2 && !(seg == 0 && op == 12 && f == 0))
            return false;

        if (op == 13 && f == 6)
        {
            if ((y & 3u) == 3u)
                return false;

            // `}var savedN:u32;{`
            auto id = rec.firstSlot() + o.pushes++;
            auto& slot = blockState->saved[id];
            slot = keep(u(0));
            address(o, 2, false);
            *slot = s->m_r16a(p(o));
            s->r4 = (s->r4.get() - 2u) & 65535u;
            s->m_w16a(s->ss_base + s->r4.get(), slot->get());
            return true;
        }

        // MOV ES/DS, [ea]. A new DS must pass its own segment check.
        if (op == 10 && f == 3)
        {
            if ((y & 65535u) == 65535u)
                return false;

            address(o, 2, true);
            *regVar(g + 10) = s->m_r16(p(o));
            return true;
        }

        auto direct = (x & 0x30000000u) == 0 && (z & 3u) == 0;

        if ((y & 65535u) > 65532u || ((y & 1u) != 0 && !(direct && op == 13 && f == 7)))
            return false;

        address(o, 4, false);
        auto full = direct && (y & 3u) == 0;
        auto next = o.next;

        if (full && op == 12 && f == 1)
        {
            this->write(this->mem, p(o) >> 2u, reg(g) | (reg(h) << 16u));
        }
        else if (full && op == 12 && f == 0 && g != 4 && h != 4)
        {
            auto pair = keep(rec.prefetched() ? ahead(o) : this->mem[p(o) >> 2u]);
            *regVar(g) = pair->get() & 65535u;
            *regVar(h) = pair->get() >> 16u;
        }
        else if (op == 12 && f == 1)
        {
            s->m_w16a(p(o), reg(g));
            s->m_w16a(p(o) + 2u, reg(h));
        }
        else if (op == 12 && f == 0 && g != 4 && h != 4)
        {
            auto first = stackArg(o, 0);
            *regVar(g) = first ? *first : s->m_r16a(p(o));
            auto second = stackArg(o, 1);
            *regVar(h) = second ? *second : s->m_r16a(p(o) + 2u);
        }
        else if (op == 10 && f <= 1)
        {
            *regVar(g) = s->m_r16a(p(o));
            *regVar(f == 1 ? 13u : 10u) = s->m_r16a(p(o) + 2u);
            advance(next);
            o.ended = true;
        }
        else if (op == 13 && f == 7)
        {
            auto ti = keep(s->m_r16(p(o)));
            auto tc = keep(s->m_r16(p(o) + 2u));
            s->r4 = (s->r4.get() - 2u) & 65535u;
            s->m_w16a(s->ss_base + s->r4.get(), s->s1.get());
            s->r4 = (s->r4.get() - 2u) & 65535u;
            s->m_w16a(s->ss_base + s->r4.get(), (s->ip.get() + next) & 65535u);
            s->ip = ti->get();
            s->s1 = tc->get();
            s->cs_base = tc->get() << 4u;
            o.ended = true;
        }
        else
        {
            return false;
        }

        return true;
    }
};

template <bool COMPACT>
JitKernel record(const JitProgram& program, std::string& error)
{
    auto kernel = std::make_unique<JitFastExec<COMPACT>>(program);

    if (!kernel->failure.empty())
    {
        error = kernel->failure;
        return {};
    }

    auto* k = kernel.get();
    auto bind = [k](GpuBuffers& b)
    {
        k->st = b[BufferId::State];
        k->mem = b[BufferId::Mem];
        k->uops = b[BufferId::Uops];
        k->audio_out = b[BufferId::Audio];
        k->ind_cf = b[BufferId::IndCompFin];
        k->ind_cold = b[BufferId::IndCold];
        k->vga_vram = b[BufferId::VgaVram];
    };

    return {std::move(kernel), bind};
}
} // namespace

JitKernel recordJitFastExec(const JitProgram& program, std::string& error)
{
    if (program.blocks.empty() || program.cases.empty())
    {
        error = "no blocks";
        return {};
    }

    return program.compact ? record<true>(program, error) : record<false>(program, error);
}
} // namespace PcShader
