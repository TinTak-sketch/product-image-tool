# 项目发布规则

本文件适用于整个仓库。

## 每次更新必须发布

- 每次完成代码或文档修改后，先运行语法检查。
- 检查 `git status --short`，确认没有客户图片、模型、运行库、令牌或日志被加入暂存区。
- 使用 `git add -A`、`git commit` 提交，并推送到 `origin/main`。
- 如果推送失败，继续重试；最终回复必须说明失败原因，不能假装已经发布。

## 禁止提交

- `input/`、`output/`、`_web/`、`_cache/`、`_tmp/`
- `_models/`、`py/`、`_libs/`、`dist/`
- 所有客户图片、视频和生成成品
- `token.txt`、`token_expires.txt`、`.env`、密钥和证书
- 日志、打包压缩包和 Python 缓存

## 验证命令

```powershell
python -m py_compile engine.py retouch.py web_server.py local_matting.py 可视化.py _dragdrop.py
```

发布后给出仓库地址和本次提交地址。
