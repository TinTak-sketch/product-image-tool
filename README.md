# 产品图精修工具

一个面向电商产品图的 Windows 本地修图工具：离线抠图、缺口补全、自动扶正、统一构图，并同时提供网页版和桌面版。

所有处理都在本机完成，不上传客户照片，不依赖云端接口，也不需要积分或授权令牌。

## 功能

- **本地离线抠图**：基于 ONNX Runtime 和 BiRefNet / RMBG / U2Net 模型。
- **缺口补全**：修复产品内部小洞和小面积外轮廓缺口；大面积遮挡会主动保留原缺口，避免生成假补丁。
- **成品扶正**：结合产品底面椭圆和左右对称轴自动摆正。
- **统一构图**：默认 2400×2400、纯白背景、主体占高 58%、水平居中。
- **多背景**：纯白、高级灰、深色、浅冰蓝、自动深浅。
- **批量处理**：网页版和桌面版都支持批量生成。
- **本地网页服务**：只监听 `127.0.0.1`，不对外网开放。

## 环境要求

- Windows 10 / 11
- Python 3.10 以上，建议 3.13 64 位
- 内存建议 8GB 以上

## 快速开始

```powershell
git clone https://github.com/TinTak-sketch/product-image-tool.git
cd product-image-tool
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python web_server.py --no-browser
```

浏览器打开：

```text
http://127.0.0.1:8790
```

桌面版：

```powershell
python 可视化.py
```

命令行批处理：

```powershell
python retouch.py --bg 纯白 --fill 0.58
```

原图放入 `input/`，成品输出到 `output/`。

## 模型准备

模型文件体积较大，且各自有独立许可证，因此**不随仓库分发**。请自行下载后放入 `_models/`，文件名需要与下表一致。

| 档位 | 文件名 | 输入尺寸 | 说明 |
| --- | --- | --- | --- |
| 高速高质量（默认） | `BiRefNet-general-bb_swin_v1_tiny-512-epoch_232.onnx` | 512 | BiRefNet Lite，速度和质量平衡 |
| 极致细节 | `BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx` | 1024 | BiRefNet General，细节更强、速度较慢 |
| 精细 | `rmbg-1.4.onnx` | 1024 | BRIA RMBG-1.4 |
| 稳定 | `u2netp.onnx` | 320 | U2NetP，体积小、速度快 |

参考来源：

- BiRefNet：<https://github.com/ZhengPeng7/BiRefNet>
- BRIA RMBG-1.4：<https://huggingface.co/briaai/RMBG-1.4>
- U2Net：<https://github.com/xuebinqin/U-2Net>

请遵守各模型自身的许可证。代码仓库的 MIT 许可证不覆盖第三方模型。

## 项目结构

```text
engine.py          命令行图像处理入口
retouch.py         抠图后处理、补缺、扶正和合成
local_matting.py   本地 ONNX 抠图
web_server.py      本地网页服务
可视化.py           Tkinter 桌面界面
web/index.html     网页界面
使用说明.txt       完整功能说明和参数解释
```

## 隐私

以下内容已被 `.gitignore` 排除，不会进入公开仓库：

- `input/`、`output/`、`_web/`、`_cache/`、`_tmp/`
- 所有客户图片和视频
- ONNX 模型、Python 运行时、DLL 和打包产物
- 令牌、密钥、日志和授权文件

## 自动发布

仓库根目录的 `AGENTS.md` 要求后续开发在完成并验证修改后提交并推送。安装过本仓库的 `post-commit` 钩子后，每次提交会自动执行 `git push origin main`。

手动发布也可以双击：

```text
发布到GitHub.bat
```

## License

代码使用 MIT License，详见 [LICENSE](LICENSE)。
