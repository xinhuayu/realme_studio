// Compile as test_vocoder_q8.cpp. No model required. Run once with native
// dispatch and again with QWEN3_TTS_V3_GENERIC=1 to cover the fallback.
#include "audio_tokenizer_decoder.cpp"
#include <cstdio>
#include <random>
#include <thread>
using namespace qwen3_tts;
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x);std::exit(1);}}while(0)
int main() {
    CHECK(realme_v3_blocks(nullptr)==15);
    for (int i=0;i<=15;++i) CHECK(realme_v3_blocks(std::to_string(i).c_str())==i);
    for (const char *v:{"","-1","01","16","1x"," 2","2 "}) CHECK(!realme_v3_blocks(v));
    for (const char *v:{"","0","1","64x","32","512","1024"}) CHECK(!realme_v3_cb_flags(v));
    CHECK(!realme_v3_cb_flags(nullptr));
    for(int n:{64,128,256,512}) {
        uint64_t flags=realme_v3_cb_flags(std::to_string(n).c_str()) | 31 | REALME_V3_REUSE;
        uint64_t u=realme_v3_ud(REALME_V3_UNIT,7,9,54,6,flags);
        CHECK((u>>40)==flags && realme_v3_cb_limit(u>>40)==n);
    }
    CHECK(realme_v3_seven_kind(nullptr)==REALME_V3_UNIT);
    for(const char *v:{"", "1", "Direct", "pack1", "off"})
        CHECK(realme_v3_seven_kind(v)==REALME_V3_UNIT);
    CHECK(realme_v3_seven_kind("direct")==REALME_V3_DIRECT7);
    CHECK(realme_v3_seven_kind("pack")==REALME_V3_PACK7);
    CHECK(realme_v3_seven_kind("ptr")==REALME_V3_PTR7);
    int schedules = 0, products = 0;
    for (int n : {1,2,3,5,6,7,23,24,25,37,73,95,96,97,149,192,193,479,1104,7425,37845,139605}) {
        for (int nth : {1,2,3,4,6,8,16,64}) for (bool balance : {false,true}) for(int cap:{48,96}) {
            std::vector<int> seen(n);
            int lo=n+1, hi=0;
            for (int ith=0; ith<nth; ++ith) {
                const realme_v3_rows rows(n,ith,nth,balance,cap);
                int tiles=0;
                for (int64_t t=rows.first; t<rows.end; t+=rows.step) {
                    const int64_t m=std::min<int64_t>(rows.block,rows.end-t);
                    CHECK(m>0 && m<=cap && t+m<=n && t%REALME_V3_MR==0);
                    tiles+=int((m+REALME_V3_MR-1)/REALME_V3_MR);
                    for(int64_t i=t;i<t+m;++i) CHECK(++seen[i]==1);
                }
                lo=std::min(lo,tiles); hi=std::max(hi,tiles);
            }
            for(int v:seen) CHECK(v==1);
            if (balance) CHECK(hi-lo<=1);
            ++schedules;
        }
    }
    // Simulate repeated execution of the same node with uneven workers.
    // Each iteration joins all workers as GGML does at a node boundary.
    int rounds=0;
    for(int nth:{1,2,4,8,16}) for(bool half:{false,true}) {
        realme_v3_schedule work(0,true,half);
        for(int n:{1,47,48,49,95,96,97,149,7425,139605}) {
            std::vector<std::atomic<int>> hits(n);
            for(auto &v:hits)v.store(0);
            std::vector<std::thread> threads;
            const int64_t block=std::min(work.cap,realme_v3_mc(n,nth));
            for(int i=0;i<nth;++i)threads.emplace_back([&]{
                for(int64_t t=work.claim(block);t<n;t=work.claim(block)) {
                    for(int64_t j=t;j<std::min<int64_t>(n,t+block);++j)++hits[j];
                    std::this_thread::yield();
                }
                work.finish(nth);
            });
            for(auto &worker:threads)worker.join();
            CHECK(work.next.load()==0 && work.done.load()==0);
            for(auto &v:hits)CHECK(v.load()==1);
            ++rounds;
        }
    }
    printf("PASS %d concurrent row coverage and queue reset checks\n",rounds);
    std::mt19937 rng(527);
    std::uniform_real_distribution<float> value(-1,1);
    for(int C:{16,96,192,384,768,1536}) for(int dilation:{1,3,9}) for(int taps:{1,2,7}) {
        if ((taps==2 && dilation!=1) || (C==1536 && taps!=2)) continue;
        constexpr int N=32;
        std::vector<float> x((REALME_V3_MC+(taps-1)*dilation)*C),w(taps*C*N);
        for(float &v:x)v=value(rng);
        for(float &v:w)v=value(rng);
        const float * row[REALME_V3_MC];
        for(int i=0;i<REALME_V3_MC;++i)row[i]=x.data()+i*C;
        for(int m:{1,2,3,4,5,6,7,17,24,95,96}) {
            std::vector<float> ref(m*N);
            realme_v3_gemm(m,row,dilation*C,taps,C,w.data(),N,ref.data());
            for(int limit:{512,256,128,64}) for(int choice:{0,1,2,3}) {
                if (limit==512 && !choice) continue;
                std::vector<float> out(m*N+16,42.0f);
                realme_v3_gemm(m,row,dilation*C,taps,C,w.data(),N,out.data(),choice&1,choice&2,limit);
                CHECK(std::memcmp(out.data(),ref.data(),m*N*sizeof(float))==0);
                for(int i=m*N;i<m*N+16;++i) CHECK(out[i]==42.0f);
                ++products;
            }
        }
    }
#if REALME_SNAKE_X86
    if(realme_v3_isa()==2) {
        int checks=0;
        for(int C:{192,384}) for(int d:{1,3,9}) {
            std::vector<float> w(7*C*C), x((96+6*d)*C);
            for(float &v:w)v=value(rng);
            for(float &v:x)v=value(rng);
            const float * row[96];
            for(int i=0;i<96;++i)row[i]=x.data()+i*C;
            for(int m:{1,2,3,4,5,6,7,8,9,10,11,12,23,37,95,96}) {
                std::vector<float> ref(m*C);
                realme_v3_gemm(m,row,d*C,7,C,w.data(),C,ref.data());
                for(int method:{0,1,2}) {
                    if(method==2 && C!=192) continue;
                    const bool pack=method==1;
                    std::vector<float> dst(m*C+2,42), tmp(m*C+2,-3);
                    if(C==384) {
                        if(pack)realme_v3_seven<384,true>(m,x.data(),d,w.data(),dst.data()+1,tmp.data()+1);
                        else realme_v3_seven<384,false>(m,x.data(),d,w.data(),dst.data()+1,nullptr);
                    } else {
                        if(pack)realme_v3_seven<192,true>(m,x.data(),d,w.data(),dst.data()+1,tmp.data()+1);
                        else if(method==2)realme_v3_seven<192,false,true>(m,x.data(),d,w.data(),dst.data()+1,nullptr);
                        else realme_v3_seven<192,false>(m,x.data(),d,w.data(),dst.data()+1,nullptr);
                    }
                    CHECK(!std::memcmp(dst.data()+1,ref.data(),m*C*sizeof(float)));
                    CHECK(dst.front()==42 && dst.back()==42 && tmp.front()==-3 && tmp.back()==-3);
                    ++checks;
                }
            }
        }
        printf("PASS %d seven-tap comparisons including all row tails and unaligned output\n",checks);
    }
#endif
    printf("PASS %s: %d row schedules and %d bitwise convolution comparisons\n",
           realme_v3_isa_name(),schedules,products);
}
