// Compile like test_vocoder_conv.cpp. No model required.
// Keep the transformer's shared backend live and measure actual GGML teams
// before, during and after independent decoder creation and release.
#include "audio_tokenizer_decoder.cpp"
#include <atomic>
#include <thread>
#include <cstdio>
using namespace qwen3_tts;
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x);std::exit(1);}}while(0)

static void option(const char * key, const char * value) {
#ifdef _WIN32
    CHECK(_putenv_s(key,value)==0);
#else
    CHECK(setenv(key,value,1)==0);
#endif
}

struct team_record {
    std::atomic<int> count{0};
    std::thread::id ids[8];
};

static void probe(ggml_tensor * dst, int ith, int nth, void * p) {
    auto * calls=static_cast<team_record *>(p);
    CHECK(ith>=0 && ith<8);
    calls->ids[ith]=std::this_thread::get_id();
    calls->count.fetch_add(1);
    if (!ith) static_cast<float *>(dst->data)[0]=float(nth);
}

static void verify_team(ggml_backend_t backend, int expected, std::thread::id * saved=nullptr, bool compare=false) {
    ggml_init_params ip={ggml_tensor_overhead()*8+ggml_graph_overhead(),nullptr,true};
    ggml_context * ctx=ggml_init(ip);
    CHECK(ctx);
    team_record calls;
    auto * x=ggml_custom_4d(ctx, GGML_TYPE_F32, 1,1,1,1, nullptr,0, probe, GGML_N_TASKS_MAX,&calls);
    auto * graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,x);
    auto * buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    CHECK(buf);
    CHECK(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    CHECK(calls.count.load()==expected && static_cast<float *>(x->data)[0]==float(expected));
    if (saved) for (int i=1; i<expected; ++i) {
        if (compare) CHECK(saved[i]==calls.ids[i]);
        else saved[i]=calls.ids[i];
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    option("QWEN3_TTS_BACKEND","cpu");
    option("QWEN3_TTS_VOCODER_BACKEND","cpu");
    option("QWEN3_TTS_THREADS","4");
    option("QWEN3_TTS_DECODE_THREADS","2");
    CHECK(realme_vocoder_threads(nullptr)==0 && realme_vocoder_threads("64")==64);
    CHECK(realme_vocoder_threads("1")==1 && realme_vocoder_threads("08")==8);
    std::string err;
    auto * main_cpu=init_preferred_backend("test",&err);
    CHECK(main_cpu && ggml_backend_is_cpu(main_cpu));
    verify_team(main_cpu,4);
    auto test=[&](const char * value,bool async,int width,bool separate) {
        option("QWEN3_TTS_DECODE_ASYNC",async ? "1" : "0");
        option("QWEN3_TTS_VOCODER_THREADS",value);
        bool own=false;
        int full=-1;
        auto * dec=realme_decoder_backend(&err,own,full);
        CHECK(dec && own==separate && (dec!=main_cpu)==separate);
        CHECK(full==width);
        verify_team(dec,width);
        verify_team(main_cpu,4);
        release_preferred_backend(dec);
        verify_team(main_cpu,4);
    };
    for (auto v:{"","0","4","-2","+8"," 8","8x","65","9999999999999999999999"}) test(v,false,4,false);
    test("8",false,8,true);
    test("1",false,1,true);
    test("8",true,8,true);
    test("",true,4,true);
    test("4",false,4,false);
    option("QWEN3_TTS_VOCODER_THREADS","8");
    option("QWEN3_TTS_DECODE_ASYNC","0");
    for (int round=0; round<3; ++round) {
        bool own=false;
        int full=0;
        auto * dec=realme_decoder_backend(&err,own,full);
        CHECK(own && full==8);
        for (auto v:{"","0","true","10"}) {
            option("QWEN3_TTS_VOCODER_POOL",v);
            CHECK(!realme_vocoder_pool_new(dec,own,full));
        }
        option("QWEN3_TTS_VOCODER_POOL","1");
        CHECK(!realme_vocoder_pool_new(main_cpu,false,4));
        CHECK(!realme_vocoder_pool_new(dec,own,1));
        auto pool=realme_vocoder_pool_new(dec,own,full);
        CHECK(pool);
        std::thread::id saved[8];
        const bool native=std::getenv("TEST_NATIVE_POOL")!=nullptr;
        verify_team(dec,8,saved);
        for (int n:{8,2,1,8,4,8}) {
            realme_vocoder_width(dec,pool,full,n);
            verify_team(dec,n,native ? saved : nullptr,true);
            verify_team(main_cpu,4);
        }
        realme_vocoder_pool_free(dec,pool);
        CHECK(!pool);
        realme_vocoder_pool_free(dec,pool);
        // A wider overlap override must temporarily detach a small pool.
        auto small=realme_vocoder_pool_new(dec,own,2);
        CHECK(small);
        for (int n:{2,8,2,4,2}) {
            realme_vocoder_width(dec,small,2,n);
            verify_team(dec,n);
        }
        realme_vocoder_pool_free(dec,small);
        release_preferred_backend(dec);
        verify_team(main_cpu,4);
    }
    puts("PASS three cycles of reuse, resize, oversized override and teardown");
    if (std::getenv("TEST_NATIVE_POOL")) puts("PASS native secondary worker identities retained");
    release_preferred_backend(main_cpu);
    puts("PASS 14 decoder policies, shared model team stays at 4 throughout");
}
