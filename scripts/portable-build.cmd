@echo off
rem Temp: portable build of f60ce7a95 (PR worktree) for the cuda13 package architectures, then cuobjdump -res-usage. No GPU process.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set T=portable
echo START %date% %time%
cmake -S strata\terminal\tools\vision -B %T%\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON -DSTRATA_VISION_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;89-real;120-real;120-virtual" -DCMAKE_CXX_STANDARD=17 || exit /b 1
cmake --build %T%\build --target strata-vision strata-vision-own-attn-test -j 16 || exit /b 1
echo BUILT %date% %time%
cuobjdump -res-usage %T%\build\own\CMakeFiles\strata_vit_own.dir\vit_gpu.cu.obj > %T%\res-usage-obj.txt 2>&1
cuobjdump -res-usage %T%\build\bin\strata-vision.exe > %T%\res-usage-exe.txt 2>&1
cuobjdump -lelf -lptx %T%\build\bin\strata-vision.exe > %T%\elf-ptx-list.txt 2>&1
echo FERTIG %date% %time%
