"""小窗播放器：pywebview + 系统 WebView2 Runtime（自带 H.264/H.265 解码）。
窗口最小 240x180，网页视频随窗口自适应；登录状态持久化保存。

用法：
    python tools/mini_player_pywebview.py [url]
默认 https://www.douyin.com/。
"""
import os
import sys
import webview

DEFAULT_URL = "https://www.douyin.com/"
PROFILE = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "小窗播放器", "profile")


def main(argv):
    url = argv[0] if argv and (argv[0].startswith("http") or argv[0].startswith("file:")) else DEFAULT_URL
    # 持久化 cookie / localStorage：private_mode=True 时 pywebview 每次启动用
    # 临时目录并在关闭时删除（edgechromium.py:123-132, winforms.py:757），
    # 抖音扫码登录状态必丢。private_mode=False + 固定 storage_path 才会保留。
    os.makedirs(PROFILE, exist_ok=True)
    print(f"[OK] creating window url={url} profile={PROFILE}", flush=True)
    window = webview.create_window(
        "小窗播放器", url,
        width=640, height=480,
        min_size=(240, 180),
        resizable=True,
    )
    webview.start(private_mode=False, storage_path=PROFILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
