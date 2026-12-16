@echo off
setlocal
pushd "%~dp0" || exit /b 1
python -X utf8 -B "%~dp0start_qwen4_pi.py" %*
set "launch_exit=%errorlevel%"
popd
exit /b %launch_exit%
