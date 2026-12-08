#pragma once
#include "operator.hpp"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <vector>
#include <atomic>

namespace znn { namespace profiling {
// Opt-in host wall time, inclusive of nested dispatch. GPU values measure
// submission, not device completion: use a GPU timeline to attribute kernels.
inline thread_local std::string current_operator;
inline const std::string& context(){return current_operator;}
struct Stats {
    struct Row { uint64_t calls=0; double total=0, maximum=0; };
    std::string path;
    std::map<std::string,Row> rows;
    std::mutex mutex;
    std::vector<std::string> events;
    Stats() { if(const char* p=std::getenv("ZNN_PROFILE_FILE")) path=p; }
    ~Stats() {
        if(path.empty())return;
        // key 内部分隔符为 ';'(device;op;shapes), 保证 CSV 列对齐
        std::ofstream f(path);
        f<<"key,calls,host_total_ms,host_max_ms\n";
        for(const auto& e:rows)f<<e.first<<','<<e.second.calls<<','<<e.second.total<<','<<e.second.maximum<<'\n';
        std::ofstream trace(path+".events.csv");
        trace<<"sequence,parent,key,host_ms\n";
        for(const auto& e:events)trace<<e<<'\n';
    }
};
inline Stats& stats(){static Stats s;return s;}
class Scope {
    using Clock=std::chrono::steady_clock;
    Stats* owner=nullptr;
    std::string key,previous;
    uint64_t sequence=0;
    bool active=false;
    Clock::time_point start;
public:
    Scope(const char* op,Span<const Tensor*> inputs) {
        auto& s=stats();if(s.path.empty() && !std::getenv("ZNN_METAL_PROFILE"))return;
        active=true;if(!s.path.empty())owner=&s;
        static std::atomic<uint64_t> next{0};sequence=++next;
        previous=current_operator;
        std::ostringstream k;k<<int(inputs[0]->device())<<';'<<op<<';';
        for(size_t i=0;i<inputs.size();++i){if(i)k<<';';for(int64_t d=0;d<inputs[i]->dim_count();++d){if(d)k<<'x';k<<inputs[i]->size(d);}}
        key=k.str();current_operator=std::to_string(sequence)+":"+key;
        for(auto& c:current_operator)if(c==',')c='|';
        start=Clock::now();
    }
    ~Scope() {
        if(!active)return;
        current_operator=previous;
        if(!owner)return;
        const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        std::lock_guard<std::mutex> lock(owner->mutex);
        std::ostringstream event;event<<sequence<<','<<(previous.empty()?"0":previous.substr(0,previous.find(':')))<<','<<key<<','<<ms;owner->events.push_back(event.str());
        auto& r=owner->rows[key];++r.calls;r.total+=ms;if(ms>r.maximum)r.maximum=ms;
    }
};
}}
