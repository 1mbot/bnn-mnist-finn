
#define AP_INT_MAX_W 32
#include "tensor.hpp"

#include <hls_stream.h>
#include "tensor.hpp"

using LhsType = ap_uint<7>;
using RhsType = float;
using OutType = float;
static constexpr auto LhsWidth = 7;
static constexpr auto RhsWidth = 32;
static constexpr auto OutWidth = 32;
static constexpr unsigned LhsFold = 1;
static constexpr unsigned RhsFold = 1;
static constexpr unsigned OutFold = 1;
using LhsTensor = tensor<LhsType, LhsFold>;
using RhsTensor = tensor<RhsType, RhsFold>;
using OutTensor = tensor<OutType, OutFold>;
#include "params.hpp"
using LhsStream = hls::stream<LhsTensor>;
using RhsStream = hls::stream<RhsTensor>;
using OutStream = hls::stream<OutTensor>;



void ElementwiseMul_hls_0 (
  LhsStream &in0_V,

  OutStream &out0_V
)
{
#pragma HLS BIND_STORAGE variable=rhs type=ROM_2P impl=AUTO
#pragma HLS ARRAY_PARTITION variable=rhs complete dim=3
#pragma HLS INTERFACE axis port=out0_V
#pragma HLS INTERFACE axis port=in0_V
#pragma HLS INTERFACE ap_ctrl_none port=return
#pragma HLS pipeline II=1 style=flp
static unsigned i0 = 0;
#pragma HLS reset variable=i0
static unsigned i1 = 0;
#pragma HLS reset variable=i1

static LhsType lhs[1][1][1];
#pragma HLS ARRAY_PARTITION variable=lhs complete dim=3
#pragma HLS BIND_STORAGE variable=lhs type=RAM_S2P impl=AUTO


if((!(true) || !in0_V.empty())) {

if(true) {
    const auto buffer = in0_V.read();
    for(std::size_t pe = 0; pe < 1; ++pe) {
    #pragma HLS unroll
        lhs[0][0][pe] = buffer[pe];
    }
}



OutTensor out_t;
for(std::size_t pe = 0; pe < 1; ++pe) {
#pragma HLS unroll
#pragma HLS INLINE recursive
    out_t[pe] = (lhs[0][0][pe] * rhs[0][0][pe]);
}
out0_V.write(out_t);

if(++i1 == 10) { i1 = 0;
if(++i0 == 1) { i0 = 0;
}}
}
}
