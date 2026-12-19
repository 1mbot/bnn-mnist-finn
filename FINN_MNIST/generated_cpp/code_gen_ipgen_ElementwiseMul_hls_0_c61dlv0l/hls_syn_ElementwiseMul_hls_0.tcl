
set config_proj_name project_ElementwiseMul_hls_0
puts "HLS project: $config_proj_name"
set config_hwsrcdir "/tmp/finn_build_1000/code_gen_ipgen_ElementwiseMul_hls_0_c61dlv0l"
puts "HW source dir: $config_hwsrcdir"
set config_proj_part "xc7z020clg400-1"
set config_bnnlibdir "/home/ameya-joshi/.finn/resources/hlslib-2d5ecee90d1e28b9"
puts "finn-hlslib dir: $config_bnnlibdir"
set config_toplevelfxn "ElementwiseMul_hls_0"
set config_clkperiod 10.0

open_project $config_proj_name
add_files $config_hwsrcdir/top_ElementwiseMul_hls_0.cpp -cflags "-std=c++14 -I/home/ameya-joshi/.finn/resources/hlslib-2d5ecee90d1e28b9 -I/home/ameya-joshi/FINN_MNIST/finn-env/lib/python3.12/site-packages/finn/_sources/custom-hls"

set_top $config_toplevelfxn
open_solution sol1
set_part $config_proj_part

set_param hls.enable_hidden_option_error false
config_compile -disable_unroll_code_size_check -pipeline_style flp
config_interface -m_axi_addr64
config_rtl -module_auto_prefix
config_rtl -deadlock_detection none
config_compile -pipeline_style flp

create_clock -period $config_clkperiod -name default
csynth_design
export_design -format ip_catalog
exit 0
