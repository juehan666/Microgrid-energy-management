# main.py
import threading
import webbrowser
from train import run_training
from visualize import plot_all, export_json, start_web_server

if __name__ == "__main__":
    # 1. 运行训练与仿真
    results = run_training()

    # 2. 绘制图表
    plot_all(results)

    # 3. 导出 JSON 数据
    export_json(results)

    # 4. 启动 Web 服务器（在后台线程中）
    import threading
    server_thread = threading.Thread(target=start_web_server, daemon=True)
    server_thread.start()

    # 自动打开浏览器
    webbrowser.open("http://127.0.0.1:8000/web/gui.html")

    # 保持主线程运行（否则 daemon 线程会退出）
    try:
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("程序已退出")