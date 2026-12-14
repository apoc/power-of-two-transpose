@echo off
setlocal
cd /d "%~dp0"
rem Use cl from PATH (Developer Command Prompt), otherwise locate Visual Studio via vswhere.
where cl >nul 2>&1 && goto build
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo Visual Studio with the C++ x64 tools not found.
    exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
:build
cl /nologo /O2 /arch:AVX2 /EHsc /std:c++20 /W4 power_of_two.cpp /Fe:power_of_two.exe
