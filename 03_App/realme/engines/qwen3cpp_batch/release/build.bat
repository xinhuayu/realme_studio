@echo off
REM Build GGML (with the gated tinyBLAS), then the engine, for any AVX2
REM processor. Run from an "x64 Native Tools Command Prompt for VS 2022"
REM (Visual Studio Build Tools, "Desktop development with C++"), which puts
REM the compiler, CMake and Ninja on the PATH. "build.bat native" builds for
REM this machine's processor only.
setlocal
cd /d "%~dp0"
set "CPU=-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"
if /i "%~1"=="native" set "CPU=-DGGML_NATIVE=ON"
where cl >nul 2>nul || (echo Run this from an x64 Native Tools Command Prompt for VS. & exit /b 1)
if not defined CMAKE_BUILD_PARALLEL_LEVEL set "CMAKE_BUILD_PARALLEL_LEVEL=4"
if not exist build mkdir build || exit /b 1
set "VNNI=OFF"
set "ENG="
if "%REALME_BUILD_VNNI%"=="0" goto configure
cl /nologo /O2 /arch:AVX2 /Tctools\vnni_probe.txt /Fobuild\probe.obj /Febuild\probe.exe >nul 2>&1
if not "%ERRORLEVEL%"=="0" goto configure
build\probe.exe
set "PROBE_RC=%ERRORLEVEL%"
if "%PROBE_RC%"=="0" if /i "%~1"=="native" set "VNNI=ON"
if "%PROBE_RC%"=="0" set "ENG=/DREALME_AVXVNNI"
if "%PROBE_RC%"=="2" set "ENG=/DREALME_AVXVNNI"
:configure
echo AVX-VNNI: GGML %VNNI%, engine runtime dispatch flag %ENG%
cmake -S ggml -B ggml\build -G Ninja -DCMAKE_BUILD_TYPE=Release %CPU% -DGGML_AVX_VNNI=%VNNI% -DGGML_OPENMP=ON -DGGML_LLAMAFILE=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF || exit /b 1
cmake --build ggml\build || exit /b 1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS:STRING=/DWIN32 /D_WINDOWS /W3 /GR /EHsc %ENG%" -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON || exit /b 1
cmake --build build --target qwen3tts_shared qwen3-tts-cli || exit /b 1
REM Windows finds DLLs beside the program, not where they were built.
for %%f in (ggml ggml-base ggml-cpu) do copy /y "ggml\build\bin\%%f.dll" build\ >nul || exit /b 1
echo built: build\qwen3-tts-cli.exe and build\qwen3tts.dll
