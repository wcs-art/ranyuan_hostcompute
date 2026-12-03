"""验证 private_mode=False + storage_path 后 cookie 能跨进程保留。
用法: python check_cookie_persist.py write|read
用本地测试页（file://），加载快、evaluate_js 不卡。
"""
import os
import sys
import time
import webview

PROFILE = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "小窗播放器", "profile")
OUT = r"C:\Users\11473\WorkBuddy\2026-11-18-11-21-06\.cookie_persist.txt"
TESTPAGE = r"C:\Users\11473\WorkBuddy\2026-11-18-11-21-06\.tmp-webview\test.html"
MODE = sys.argv[1] if len(sys.argv) > 1 else "read"
WIN = None

WRITE_JS = "localStorage.setItem('wb_ls','persist_67890'); document.title='WB_WRITTEN'; 'written'"
READ_JS = "JSON.stringify({ls:localStorage.getItem('wb_ls'), title:document.title})"


def run():
    time.sleep(3)
    lines = []
    try:
        if MODE == "write":
            lines.append("WRITE=" + str(WIN.evaluate_js(WRITE_JS)))
        else:
            lines.append("READ=" + str(WIN.evaluate_js(READ_JS)))
    except Exception as e:
        lines.append("ERR=" + repr(e))
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(f"[{MODE}] " + "\n".join(lines) + "\n")
    print(lines, flush=True)
    time.sleep(1)
    try:
        WIN.destroy()
    except Exception:
        pass


os.makedirs(PROFILE, exist_ok=True)
if MODE == "read" and os.path.exists(OUT):
    os.remove(OUT)
WIN = webview.create_window("cookie-test", "file:///" + TESTPAGE.replace("\\", "/"),
                            width=400, height=300)
webview.start(run, private_mode=False, storage_path=PROFILE)
