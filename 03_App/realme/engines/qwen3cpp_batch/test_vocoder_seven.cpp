// Paired single-worker microbenchmark on actual residual activations.
// Compile like test_vocoder_blocks.cpp. Run with one CPU thread, 12
// predictor steps and the original 4 private fixtures and references.
// The extra products never feed the decoder. Do not time this whole decode.
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <cstring>
#include <algorithm>
// Compile with /DREALME_TEST_PTR to compare ptr against direct and
// control on block 3 alone, keeping the same balanced rotation.
#define CHECK(x) do { if(!(x)) { std::cerr << "Failed " #x << " line " << __LINE__ << '\n'; std::exit(1); } } while(0)
static void compare_products(int64_t width, int64_t dilation, int64_t t, const float * const * row,
                             const float * weights, const float * expected);
#define REALME_V3_PROFILE_PART(n) do { \
    if ((n)==1 && nth==1 && !q1 && taps==7 && M==96 && (C==192 || C==384)) \
        compare_products(C,d,t0,row,p1,z1); \
} while(0)
#include "audio_tokenizer_decoder.cpp"
#undef REALME_V3_PROFILE_PART
using namespace qwen3_tts;
static int input_id;
static std::ofstream results;
static int triples;

static void compare_products(int64_t width, int64_t dilation, int64_t t, const float * const * row,
                             const float * weights, const float * expected) {
#if REALME_SNAKE_X86
    // Sample 12 full chunks per input and unit. Spread them along the
    // signal, cycling through all six orders twice at each shape.
#ifdef REALME_TEST_PTR
    if(width!=192)return;
#endif
    const int64_t spacing=96*(width==384 ? 4 : 16);
    if(t%spacing || t/spacing>=12)return;
    const int permutations[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
    const int index=int(t/spacing);
    const auto &order=permutations[(index+input_id)%6];
    static std::vector<float> dst(96*384),tmp(96*384);
    int64_t ns[3]={};
    for(int which:order) {
        const auto begin=std::chrono::steady_clock::now();
        if(which==0)realme_v3_gemm(96,row,dilation*width,7,width,weights,width,dst.data());
        else if(width==384) {
            if(which==1)realme_v3_seven<384,false>(96,row[0],dilation,weights,dst.data(),nullptr);
            else realme_v3_seven<384,true>(96,row[0],dilation,weights,dst.data(),tmp.data());
        } else {
            if(which==1)realme_v3_seven<192,false>(96,row[0],dilation,weights,dst.data(),nullptr);
#ifdef REALME_TEST_PTR
            else realme_v3_seven<192,false,true>(96,row[0],dilation,weights,dst.data(),nullptr);
#else
            else realme_v3_seven<192,true>(96,row[0],dilation,weights,dst.data(),tmp.data());
#endif
        }
        ns[which]=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
        CHECK(!std::memcmp(dst.data(),expected,96*width*sizeof(float)));
    }
    results<<input_id<<','<<width<<','<<dilation<<','<<t<<','<<order[0]<<order[1]<<order[2]
           <<','<<ns[0]<<','<<ns[1]<<','<<ns[2]<<'\n';
    ++triples;
#endif
}

int main(int argc,char **argv) {
    CHECK(argc==5 && realme_v3_isa()==2);
    CHECK(!std::ifstream(argv[4]));
    results.open(argv[4]);
    CHECK(results);
#ifdef REALME_TEST_PTR
    const int expected_triples=144;
    results<<"input,width,dilation,row,order,control_ns,direct_ns,ptr_ns\n";
#else
    const int expected_triples=288;
    results<<"input,width,dilation,row,order,control_ns,direct_ns,pack_ns\n";
#endif
    AudioTokenizerDecoder dec;
    CHECK(dec.load_model(argv[1]));
    for(int i: {0,2,3,1}) {
        input_id=i;
        std::ifstream codes(std::string(argv[2])+"/"+std::to_string(i)+".i32",std::ios::binary|std::ios::ate);
        std::ifstream ref(std::string(argv[3])+"/"+std::to_string(i)+".f32",std::ios::binary|std::ios::ate);
        CHECK(codes && ref);
        int n=int(codes.tellg()),len=int(ref.tellg());
        CHECK(n>0 && n%64==0 && len>0 && len%4==0);
        std::vector<int32_t> c(n/4);std::vector<float> audio,expected(len/4);
        CHECK(codes.seekg(0).read((char*)c.data(),n));
        CHECK(ref.seekg(0).read((char*)expected.data(),len));
        CHECK(n/64<220);
        CHECK(dec.decode(c.data(),n/64,audio));
        CHECK(audio.size()==expected.size() && std::memcmp(audio.data(),expected.data(),len)==0);
    }
    results.close();
    CHECK(results.good() && triples==expected_triples);
    std::cout<<"PASS "<<triples<<" matched triples and four reference audios"<<std::endl;
    return 0;
}
