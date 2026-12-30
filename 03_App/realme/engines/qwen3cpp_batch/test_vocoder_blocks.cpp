// Decoder-only replay. Use a private directory with 0..3.i32 from
// test_capture_codes.cpp and a new output directory. The speaker and the
// language model are not loaded. Pass tokenizer GGUF, input directory,
// output directory, then one or more PBF settings (panel, balance, fuse).
// Optionally append :CB:REUSE:BLOCKS e.g. 000:256:1:3. First pass
// is the control for byte comparisons. Append +direct, +pack or +ptr for
// the selected middle blocks, e.g. 000:512:0:2+direct. Each input contains 16 int32 per frame.
// Optional trailing ~q, ~h, ~qh for queue, half or both. @85 limits
// the test process to logical CPUs in decimal mask 85 for this pass.
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <cstdint>
#include <algorithm>
#define CHECK(x) do { if (!(x)) { std::cerr<<"Failed " #x<<" at line "<<__LINE__<<'\n'; std::exit(1); } } while (0)
namespace block_test {
using Clock=std::chrono::steady_clock;
static int64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();}
static int cpu(){
#ifdef _WIN32
    return (int)GetCurrentProcessorNumber();
#else
    return -1;
#endif
}
struct stamp {
    int64_t begin,end,c,rows,d;
    int kind,nth;
    uint64_t flags;
    int kernel;
    int64_t part[4];
    bool queue;
    int64_t cap,assigned,chunks;
    int first_cpu,last_cpu,changes;
};
struct alignas(64) timeline { stamp ops[17]; int count; };
static timeline worker[64];
struct timer {
    stamp *op;
    int64_t start=0;
    void sample() {
        const int id=cpu();
        if(id!=op->last_cpu) ++op->changes;
        op->last_cpu=id;
    }
    void chunk(int64_t m) {
        ++op->chunks;
        op->assigned+=m;
        sample();
    }
    void mark(int next) {
        const auto t=now();
        if(next>0)op->part[next-1]+=t-start;
        start=t;
    }
    timer(int i,int nth,int kind,int64_t c,int64_t rows,int64_t dilation,uint64_t flags,int kernel) {
        CHECK(i>=0 && i<nth && nth<=64);
        auto &w=worker[i];
        CHECK(w.count<17);
        op=&w.ops[w.count++];
        *op={now(),0,c,rows,dilation,kind,nth,flags,kernel,{}};
        op->first_cpu=op->last_cpu=cpu();
    }
    ~timer(){sample();op->end=now();}
};
}
#define REALME_V3_PROFILE_OP(...) block_test::timer timer_for_node(__VA_ARGS__)
#define REALME_V3_PROFILE_PART(n) timer_for_node.mark(n)
#define REALME_V3_PROFILE_CHUNK(t,m) timer_for_node.chunk(m)
#define REALME_V3_PROFILE_SCHEDULE(q,limit) do { timer_for_node.op->queue=(q); timer_for_node.op->cap=(limit); } while(0)
#include "audio_tokenizer_decoder.cpp"
#undef REALME_V3_PROFILE_SCHEDULE
#undef REALME_V3_PROFILE_CHUNK
#undef REALME_V3_PROFILE_PART
#undef REALME_V3_PROFILE_OP
using namespace block_test;
static void option(const char*key,const std::string &val) {
#ifdef _WIN32
    CHECK(_putenv_s(key,val.c_str())==0);
#else
    CHECK(setenv(key,val.c_str(),1)==0);
#endif
}
int main(int argc,char **argv){
    CHECK(argc>=5);
    std::string input(argv[2]),out(argv[3]);
    std::vector<int32_t> codes[4];
    std::vector<float> ref[4];
    for(int i=0;i<4;++i){
        std::ifstream f(input+"/"+std::to_string(i)+".i32",std::ios::binary|std::ios::ate);
        CHECK(f);
        auto len=static_cast<int64_t>(f.tellg());
        CHECK(len>0 && len<220*64 && len%64==0);
        codes[i].resize(len/4); f.seekg(0);
        CHECK(f.read(reinterpret_cast<char*>(codes[i].data()),len));
        for(auto v:codes[i]) CHECK(v>=0 && v<2048);
    }
    qwen3_tts::AudioTokenizerDecoder decoder;
    CHECK(decoder.load_model(argv[1]));
    CHECK(!std::ifstream(out+"/ops.csv"));
    for(int i=0;i<4;++i) CHECK(!std::ifstream(out+"/"+std::to_string(i)+".f32"));
    CHECK(!std::ifstream(out+"/workers.csv"));
    std::ofstream workers(out+"/workers.csv");
    CHECK(workers);
    workers<<"pass,setting,input,op,worker,start_ns,end_ns,assigned,chunks,first_cpu,last_cpu,changes,queue,cap,first_ns,point_ns\n";
#ifdef _WIN32
    DWORD_PTR allowed=0,system=0;
    CHECK(GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system));
    DWORD_PTR current=allowed;
#endif
    std::ofstream csv(out+"/ops.csv");
    CHECK(csv);
    csv<<"pass,setting,input,frames,samples,decode_ns,op,block,kind,channels,rows,dilation,flags,threads,span_ns,fastest_ns,slowest_ns,total_worker_ns,kernel,first_ns,activation_ns,point_ns,output_ns,seven_worker_ns\n";
    for(int pass=0;pass<argc-4;++pass){
        const std::string label(argv[pass+4]);
        const size_t at=label.find('@');
#ifdef _WIN32
        DWORD_PTR affinity=allowed;
        if(at!=std::string::npos) {
            auto value=label.substr(at+1);
            CHECK(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos);
            affinity=std::stoull(value);
            CHECK(affinity && (affinity & allowed)==affinity);
        }
        if(current!=affinity) {
            CHECK(SetProcessAffinityMask(GetCurrentProcess(),affinity));
            current=affinity;
        }
#else
        CHECK(at==std::string::npos);
#endif
        const auto base=label.substr(0,at);
        const size_t tilde=base.find('~');
        const auto sched=tilde==std::string::npos ? "" : base.substr(tilde+1);
        CHECK(sched=="" || sched=="q" || sched=="h" || sched=="qh");
        const bool queue=sched.find('q')!=std::string::npos,half=sched.find('h')!=std::string::npos;
        option("QWEN3_TTS_V3_QUEUE",queue ? "1" : "0");
        option("QWEN3_TTS_V3_HALF",half ? "1" : "0");
        const auto config=base.substr(0,tilde);
        size_t plus=config.find('+');
        std::string setting=config.substr(0,plus);
        std::string seven=plus==std::string::npos ? "off" : config.substr(plus+1);
        CHECK(seven=="off" || seven=="direct" || seven=="pack" || seven=="ptr");
        option("QWEN3_TTS_V3_SEVEN",seven);
        size_t a=setting.find(':');
        size_t b=a==std::string::npos ? a : setting.find(':',a+1);
        size_t c=b==std::string::npos ? b : setting.find(':',b+1);
        CHECK(setting.substr(0,a).size()==3 && setting.substr(0,a).find_first_not_of("01")==std::string::npos);
        bool custom=a!=std::string::npos;
        CHECK(!custom || (b!=std::string::npos && c!=std::string::npos && setting.find_first_not_of("0123456789:")==std::string::npos));
        std::string cb=custom ? setting.substr(a+1,b-a-1) : "512";
        std::string reuse=custom ? setting.substr(b+1,c-b-1) : "0";
        std::string blocks=custom ? setting.substr(c+1) : "15";
        CHECK(cb=="512" || cb=="256" || cb=="128" || cb=="64");
        CHECK(reuse=="0" || reuse=="1");
        CHECK(!blocks.empty() && blocks.size()<=2 && blocks.find(':')==std::string::npos);
        int mask=std::stoi(blocks);
        CHECK(mask<=15 && blocks==std::to_string(mask));
        option("QWEN3_TTS_V3_CB",cb);
        option("QWEN3_TTS_V3_REUSE",reuse);
        option("QWEN3_TTS_V3_BLOCKS",blocks);
        option("QWEN3_TTS_V3_PANEL",setting.substr(0,1));
        option("QWEN3_TTS_V3_BALANCE",setting.substr(1,1));
        option("QWEN3_TTS_V3_FUSE",setting.substr(2,1));
        double total=0,times[5]={};
        for(int i:{0,2,3,1}){
            auto &code=codes[i];int frames=int(code.size()/16);
            std::vector<float> audio;
            for(auto &w:worker) w.count=0;
            int64_t start=now();
            CHECK(decoder.decode(code.data(),frames,audio));
            int64_t elapsed=now()-start;
            total+=elapsed*1e-9;
            CHECK(audio.size()==size_t(frames*1920-555));
            if(pass==0){
                ref[i]=audio;
                std::ofstream f(out+"/"+std::to_string(i)+".f32",std::ios::binary);
                CHECK(f.write(reinterpret_cast<const char*>(audio.data()),audio.size()*sizeof(float)));
                f.close(); CHECK(f.good());
            }else CHECK(ref[i].size()==audio.size() && !std::memcmp(audio.data(),ref[i].data(),audio.size()*sizeof(float)));
            CHECK(worker[0].count==17);
            for(int j=0;j<17;++j){
                auto &s=worker[0].ops[j];
                int block=(j+3)/4;
                int64_t t0=s.begin,t1=s.end,lo=elapsed,hi=0,sum=0;
                CHECK(s.kind==(j==0 ? 1 : (j%4==1 ? 2 : 3)));
                CHECK(bool(s.flags & qwen3_tts::REALME_V3_PANEL)==(setting[0]=='1'));
                CHECK(bool(s.flags & qwen3_tts::REALME_V3_BALANCE)==(s.kind!=2 && setting[1]=='1'));
                bool selected=block && (mask & (1<<(block-1)));
                bool tailored=selected && s.kind==3 && (block==2 || block==3) &&
                              seven!="off" && (seven!="ptr" || block==3) && qwen3_tts::realme_v3_isa()==2;
                CHECK(s.kernel==(tailored ? (seven=="direct" ? 4 : (seven=="pack" ? 5 : 6)) : s.kind));
                CHECK(bool(s.flags & qwen3_tts::REALME_V3_FUSE)==
                      (!tailored && s.kind==3 && block>=3 && setting[2]=='1' && qwen3_tts::realme_v3_isa()==2));
                int64_t parts[4]={}, first_sum=0;
                CHECK(qwen3_tts::realme_v3_cb_limit(s.flags)==(selected ? std::stoi(cb) : 512));
                CHECK(bool(s.flags & qwen3_tts::REALME_V3_REUSE)==(selected && s.kind==3 && reuse=="1"));
                int64_t assigned=0;
                for(int k=0;k<s.nth;++k){
                    CHECK(worker[k].count==17);
                    auto &v=worker[k].ops[j];
                    CHECK(v.kind==s.kind && v.rows==s.rows && v.c==s.c && v.d==s.d && v.flags==s.flags && v.nth==s.nth);
                    CHECK(v.kernel==s.kernel);
                    CHECK(v.queue==(queue && selected && s.kind==3));
                    CHECK(v.cap==(half && selected && s.kind==3 ? 48 : 96));
                    assigned+=v.assigned;
                    workers<<pass<<','<<label<<','<<i<<','<<j<<','<<k<<','<<v.begin-start<<','<<v.end-start
                           <<','<<v.assigned<<','<<v.chunks<<','<<v.first_cpu<<','<<v.last_cpu<<','<<v.changes
                           <<','<<v.queue<<','<<v.cap<<','<<v.part[0]<<','<<v.part[2]<<'\n';
                    // Sum each component on the worker finishing last, so
                    // they partition one worker timeline within the span.
                    if(v.end>=t1) std::copy(v.part,v.part+4,parts);
                    first_sum+=v.part[0];
                    t0=std::min(t0,v.begin); t1=std::max(t1,v.end);
                    lo=std::min(lo,v.end-v.begin); hi=std::max(hi,v.end-v.begin);sum+=v.end-v.begin;
                }
                CHECK(assigned==(s.kind==3 ? s.rows : 0));
                times[block]+=(t1-t0)*1e-9;
                CHECK(parts[0]+parts[1]+parts[2]+parts[3]<=t1-t0);
                csv<<pass<<','<<label<<','<<i<<','<<frames<<','<<audio.size()<<','<<elapsed<<','<<j<<','<<block<<','<<s.kind<<','<<s.c<<','<<s.rows<<','<<s.d<<','<<s.flags<<','<<s.nth<<','<<t1-t0<<','<<lo<<','<<hi<<','<<sum<<','<<s.kernel;
                for(auto value:parts)csv<<','<<value;
                csv<<','<<first_sum<<'\n';
            }
            workers.flush(); CHECK(workers.good());
            csv.flush();CHECK(csv.good());
        }
        printf("pass %d %s total %.4f initial %.4f blocks %.4f %.4f %.4f %.4f exact\n",pass,label.c_str(),total,times[0],times[1],times[2],times[3],times[4]);
        fflush(stdout);
    }
}
