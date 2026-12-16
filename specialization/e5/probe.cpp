// Standalone lab executable. No patch to llama.cpp, weights or production server.
#define NOMINMAX
#include <windows.h>
#include "llama.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

static void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

static FARPROC symbol(const char *name) {
    for (auto lib : {"llama.dll","ggml-base.dll","ggml.dll"}) {
        auto ptr = GetProcAddress(GetModuleHandleA(lib), name);
        if (ptr) return ptr;
    }
    throw std::runtime_error(name);
}

#define API(fn) reinterpret_cast<decltype(&fn)>(symbol(#fn))

struct Probe {
    bool active = false;
    int layer = -1;
    std::set<int> mask;
    float factor = 1;
    json layers;
    std::string error;

    bool visit(ggml_tensor *t, bool ask) {
        if (!active) return false;
        int il;
        const bool top = sscanf_s(t->name, "ffn_moe_slots-%d", &il)==1 &&
                         "ffn_moe_slots-"+std::to_string(il)==t->name;
        const bool raw = sscanf_s(t->name, "ffn_moe_weights-%d", &il)==1 &&
                         "ffn_moe_weights-"+std::to_string(il)==t->name;
        const bool weighted = sscanf_s(t->name, "ffn_moe_weighted-%d", &il)==1 &&
                              "ffn_moe_weighted-"+std::to_string(il)==t->name;
        if (ask) return top || weighted || raw;
        check((top || weighted || raw) && il>=0 && il<40, t->name);
        auto &row = layers[il];
        if (raw) {
            check(t->type==GGML_TYPE_F32 && t->ne[1]==8 && t->ne[2]==1, "raw weights");
            std::vector<float> values(8);
            API(ggml_backend_tensor_get)(t,values.data(),0,32);
            row["raw"] = values;
        }
        if (top) {
            check(t->op==GGML_OP_GET_ROWS,"host lookup");
            t=t->src[1];
            check(t->type==GGML_TYPE_I32 && t->ne[0]==8 && t->ne[1]==1 && !row.contains("ids"), "topk");
            std::vector<int> ids(8);
            API(ggml_backend_tensor_get)(t,ids.data(),0,32);
            row["ids"] = ids;
        }
        if (weighted) {
            check(t->op==GGML_OP_MUL && t->type==GGML_TYPE_F32 && t->ne[1]==8 &&
                  t->ne[2]==1 && t->nb[1]==sizeof(float)*t->ne[0], "weighted shape");
            auto w = t->src[1];
            check(w->type==GGML_TYPE_F32 && w->ne[0]==1 && w->ne[1]==8, "weight operand");
            std::vector<float> weights(8), data(8*t->ne[0]);
            API(ggml_backend_tensor_get)(w,weights.data(),0,32);
            API(ggml_backend_tensor_get)(t,data.data(),0,4*data.size());
            row["effective"] = weights;
            row["applied"] = json::array();
            for (int i=0;i<8;++i) {
                int id = row.at("ids").at(i);
                const bool hit = il==layer && mask.count(id);
                double norm = 0;
                for (int k=0;k<t->ne[0];++k) {
                    auto &x = data[i*t->ne[0]+k];
                    norm += double(x)*x;
                    if (hit) x *= factor;
                }
                row["norm"].push_back(std::sqrt(norm));
                if (hit) row["applied"].push_back(id);
            }
            if (il==layer) {
                API(ggml_backend_tensor_set)(t,data.data(),0,4*data.size());
                std::vector<float> readback(data.size());
                API(ggml_backend_tensor_get)(t,readback.data(),0,4*data.size());
                check(data==readback,"readback");
            }
        }
        return true;
    }
};

static bool callback(ggml_tensor *t, bool ask, void *ptr) {
    auto &probe = *static_cast<Probe*>(ptr);
    try { return probe.visit(t,ask); }
    catch (const std::exception &e) {
        probe.error=e.what();
        std::cerr<<"E5 callback: "<<e.what()<<std::endl;
        return true; // do not skip the rest of a graph split on a failed observation
    }
}

static std::vector<int> tokenize(const llama_vocab *v, const std::string &s, bool special) {
    std::vector<int> ids(s.size()+32);
    int n=API(llama_tokenize)(v,s.data(),int(s.size()),ids.data(),int(ids.size()),special,special);
    check(n>0 && n<1024,"tokenize");
    ids.resize(n);
    return ids;
}

static json run(llama_context *ctx, const llama_vocab *v, Probe &p, const json &job) {
    auto tokens = tokenize(v,job.at("prompt"),true);
    auto answer = tokenize(v,job.at("answer"),false);
    int pos = job.value("position",1);
    check(pos>=1 && pos<int(answer.size()),"position");
    tokens.insert(tokens.end(),answer.begin(),answer.begin()+pos);
    const int target = answer[pos];
    p = Probe{};
    p.layer = job.value("layer",-1);
    p.factor = job.value("factor",1.f);
    p.mask = job.value("mask",std::set<int>{});
    check(p.factor==0 || p.factor==.5f || p.factor==1,"factor");
    auto mem = API(llama_get_memory)(ctx);
    API(llama_memory_clear)(mem,true);
    check(API(llama_memory_seq_pos_max)(mem,0)==-1,"reset");
    int n = int(tokens.size())-1;
    check(n>1 && n<=32,"prefix length");
    check(API(llama_decode)(ctx,API(llama_batch_get_one)(tokens.data(),n))==0,"prefill");
    API(llama_synchronize)(ctx);
    std::cerr<<"E5 prefix "<<n<<std::endl;
    p.active=true;
    int rc=API(llama_decode)(ctx,API(llama_batch_get_one)(&tokens[n],1));
    API(llama_synchronize)(ctx);
    p.active=false;
    check(p.error.empty(),p.error);
    check(rc==0 && API(llama_memory_seq_pos_max)(mem,0)==n,"decode");
    auto logits = API(llama_get_logits_ith)(ctx,-1);
    check(logits!=nullptr,"logits");
    int size = API(llama_vocab_n_tokens)(v);
    int best=0, rank=1, other=target==0?1:0;
    for (int i=0;i<size;i++) {
        check(std::isfinite(logits[i]),"nonfinite logits");
        if (logits[i]>logits[best]) best=i;
        if (i!=target && logits[i]>logits[other]) other=i;
        if (logits[i]>logits[target]) ++rank;
    }
    double sum=0;
    for (int i=0;i<size;i++) sum+=std::exp(double(logits[i])-logits[best]);
    return {{"prefix",tokens},{"answer",answer},{"target",target},{"best",best},{"rank",rank},
            {"margin",logits[target]-logits[other]},{"logit",logits[target]},
            {"nll",std::log(sum)+logits[best]-logits[target]},{"layers",p.layers}};
}

int main(int argc,char **argv) try {
    check(argc==3,"model path and mode required");
    check(LoadLibraryA("ggml-base.dll") && LoadLibraryA("ggml.dll") && LoadLibraryA("llama.dll"),"DLL");
    API(ggml_backend_load_all)();
    API(llama_backend_init)();
    auto cpu=API(ggml_backend_dev_by_type)(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(cpu && API(ggml_backend_dev_by_type)(GGML_BACKEND_DEVICE_TYPE_GPU),"backend");
    auto buf=API(ggml_backend_dev_buffer_type)(cpu);
    llama_model_tensor_buft_override overrides[]={{"per_layer_token_embd",buf},
        {R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)",buf},{nullptr,nullptr}};
    auto mp=API(llama_model_default_params)();
    mp.n_gpu_layers=99;
    mp.tensor_buft_overrides=overrides;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    auto model=API(llama_model_load_from_file)(argv[1],mp);
    check(model,"model");
    auto cp=API(llama_context_default_params)();
    cp.n_ctx=4096;
    cp.n_batch=2048;
    cp.n_ubatch=1024;
    cp.n_seq_max=1;
    cp.type_k=cp.type_v=GGML_TYPE_Q8_0;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.moe_cache_size=size_t(5120)<<20;
    cp.moe_cache_cpu_share=0;
    Probe probe;
    if (std::string(argv[2])=="lab") {
        cp.cb_eval=callback;
        cp.cb_eval_user_data=&probe;
    }
    auto ctx=API(llama_init_from_model)(model,cp);
    check(ctx,"context");
    std::string line;
    while (std::getline(std::cin,line)) {
        auto result=run(ctx,API(llama_model_get_vocab)(model),probe,json::parse(line));
        std::cout<<result.dump()<<std::endl;
    }
    API(llama_free)(ctx);
    API(llama_model_free)(model);
    API(llama_backend_free)();
    return 0;
} catch (const std::exception &e) {
    std::cerr<<"E5 error: "<<e.what()<<std::endl;
    return 1;
}
