# oneDNN 3.13.4 generated headers

These are the real generated `oneapi/dnnl/dnnl_config.h` and
`oneapi/dnnl/dnnl_version.h`, not the root-level forwarding wrappers.
Keep the upstream license and platform-dependent export macros intact.

ZNN uses these headers to declare dynamically loaded oneDNN functions. They
do not install a oneDNN runtime or enable OpenMP in the ZNN build on macOS.

`restore_deps.sh onednn` installs them under `include/oneapi/dnnl/` even when
an existing installation is present, repairing the broken v2 acceptance pack.
`check_onednn_headers.cpp` must compile against the restored public headers.
