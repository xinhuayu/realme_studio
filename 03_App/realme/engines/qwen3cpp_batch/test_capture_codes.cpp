// Local-only voice fixture. Use an empty private output directory. Never ship codes.
// Pass transformer GGUF, 1024-float embedding, output directory and four texts.
#include "qwen3_tts.h"
#include "gguf_loader.h"
#define REALME_BATCH_NO_API
#include "realme_batch.inc"
#include <fstream>
#include <iostream>
using namespace qwen3_tts;
#define CHECK(x) do { if (!(x)) { std::cerr << "Failed " #x << '\n'; return 1; } } while(0)
int main(int argc,char **argv) {
    CHECK(argc==8);
    std::ifstream input(argv[2],std::ios::binary);
    float emb[1024];
    CHECK(input.read(reinterpret_cast<char*>(emb),sizeof(emb)));
    CHECK(input.peek()==EOF);
    TextTokenizer tokenizer;
    { GGUFLoader loader; CHECK(loader.open(argv[1])); CHECK(tokenizer.load_from_gguf(loader.get_ctx())); }
    TTSTransformer t;
    CHECK(t.load_model(argv[1]));
    CHECK(t.get_config().n_codebooks==16);
    std::vector<realme_batch::seq> seqs(16);
    for(int i=0;i<16;++i)seqs[i].tokens=tokenizer.encode_for_tts(argv[4+i%4]);
    realme_runtime_state state;
    state.options={4194303,4097};
    realme_call_scope scope(state);
    CHECK(scope.acquired);
    t.clear_kv_cache();
    std::string err;
    if(!realme_batch::generate(t,seqs,emb,220,2050,1.05f,0.f,50,err)){
        std::cerr << err << '\n';return 1;
    }
    for(int i=0;i<16;++i){
        const auto &v=seqs[i].codes;
        CHECK(!v.empty() && v.size()%16==0 && v.size()<16*220 && v==seqs[i%4].codes);
    }
    for(int i=0;i<4;++i){
        const auto &v=seqs[i].codes;
        const std::string path=std::string(argv[3])+"/"+std::to_string(i)+".i32";
        CHECK(!std::ifstream(path,std::ios::binary));
        std::ofstream out(path,std::ios::binary);
        CHECK(out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(int32_t)));
        out.close(); CHECK(out.good());
        std::cout<<"fixture "<<i<<" frames "<<v.size()/16<<"\n";
    }
    return 0;
}
