@echo off
rem zbuild_dll.bat - Three-backend DLL (CUDA+Vulkan+CPU, delete-first)
set MSVC=E:\Tools\IDEs\VS\2019\Community\VC\Tools\MSVC\14.29.30133
set WININC=E:\Windows Kits\10\Include\10.0.22621.0
set WINLIB=E:\Windows Kits\10\Lib\10.0.22621.0
set CUDAROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4
set PATH=%MSVC%\bin\Hostx64\x64;E:\Windows Kits\10\bin\10.0.22621.0\x64;E:\Tools\IDEs\Cmake\cmake-3.22.1\bin;%CUDAROOT%\bin;%PATH%
set INCLUDE=%MSVC%\include;%WININC%\ucrt;%WININC%\um;%WININC%\shared;%CUDAROOT%\include
set LIB=%MSVC%\lib\x64;%WINLIB%\ucrt\x64;%WINLIB%\um\x64;%CUDAROOT%\lib\x64
set NVCC_PREPEND_FLAGS=-ccbin %MSVC%\bin\Hostx64\x64
cd /d E:\Documents\ZShared\ZProjs\ZSpeedAI\ZInfer

del /q build-dll\znn.dll build-dll\znn.lib 2>nul

rem Header guard. ninja records NO MSVC header dependencies in this tree: under
rem code page 936 cl prints GBK "including file" lines while rules.ninja expects
rem the UTF-8 prefix (ninja -t deps => #deps 0). After a header/layout change an
rem incremental build would silently link stale objects into a struct-mismatched
rem DLL (seen 2026-12-12: Conv2dOptions grew 8 bytes, 58 of 71 objects stayed old).
rem robocopy /L /XO lists headers newer than the last-build mirror; exit code
rem bit 1 = there are some => clean first. The mirror is re-synced after the build.
set HDRCLEAN=
for %%D in (include src build-dll\vkgen) do (
    robocopy "%%D" "build-dll\.hdrmirror\%%D" *.hpp *.h /s /L /XO /NFL /NDL /NJH /NJS /NC /NS /NP >nul 2>&1
    if errorlevel 8 (
        echo [zbuild_dll] header scan failed for %%D
        exit /b 1
    )
    if errorlevel 1 set HDRCLEAN=1
)

if not exist build-dll\CMakeCache.txt (
    cmake -S . -B build-dll -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="/utf-8" -DZNN_CUDA=ON -DZNN_VULKAN=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DZNN_BUILD_DLL=ON -DZNN_BUILD_TESTS=OFF -DZNN_BUILD_TESTKIT=OFF || exit /b 1
)
if defined HDRCLEAN (
    echo [zbuild_dll] header changed since last build: clean rebuild
    cmake --build build-dll --target clean >nul 2>&1
)
cmake --build build-dll --target znn || exit /b 1
for %%D in (include src build-dll\vkgen) do (
    robocopy "%%D" "build-dll\.hdrmirror\%%D" *.hpp *.h /s /XO /NFL /NDL /NJH /NJS /NC /NS /NP >nul 2>&1
)

rem pair-deploy: prebuilt oneDNN ships beside znn.dll (missing = silent Eigen fallback + one-time warn)
if exist third_party\onednn\bin\dnnl.dll copy /y third_party\onednn\bin\dnnl.dll build-dll\ >nul || exit /b 1
exit /b 0
