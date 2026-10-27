#pragma once
#include "znn.hpp"
namespace znn {
struct ConvFusedOptions {Conv2dOptions conv; bool bias=false; bool silu=false;};
}
