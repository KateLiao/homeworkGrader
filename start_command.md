用项目里的虚拟环境启动
.\.venv322\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

改代码后想自动重启，可以加 --reload：
.\.venv322\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000

前端一般在 http://127.0.0.1:8000/app/

端口被占用时
可先查再杀（与刚才自动执行的方式一致）：
Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
记下 PID 后：
Stop-Process -Id <PID> -Force