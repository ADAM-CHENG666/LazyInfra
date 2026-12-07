# Infra宝典

大模型基础设施教程：从一次参数更新出发，沿张量、梯度和通信理解并行、算子、模型、硬件、性能优化，以及推理和 Agent RL。

阅读网站：[LazyInfra GitHub Pages](https://lazyagi.github.io/LazyInfra/)

## 本地构建

需要 Python 3.12+ 和 Node.js 22+：

```bash
python -m pip install -r requirements.txt
npm ci
python build.py
python -m http.server 8000 --directory dist
```

随后打开 `http://127.0.0.1:8000/`。`dist/index.html` 是封面，`dist/contents.html` 是全书目录，`dist/quick.html` 是知识速查。

## Pages 新版预览

正式版在 `/LazyInfra/`，首页的「新版预览」通往 `/LazyInfra/dev/`。`main` 的发布工作流把正式版和 `DEV_PREVIEW_SHA` 指定的新版提交合成同一个 Pages 发布包。日常推送 `dev` 会生成可下载预览包。更新在线预览时，先确认对应提交的预览构建通过，再在 `main` 更新这个 SHA。

## 代码结构

| 路径 | 用途 |
| --- | --- |
| `chapters/` | 各章 Markdown 正文 |
| `illustrations/`、`figures/` | 插图、来源与许可信息 |
| `labs/` | 教程中的小实验与示例数据 |
| `build.py`、`book_plates.py`、`math_render.py`、`quick_lookup.py` | 静态页面构建、公式和插图处理 |
| `cover.html`、`cover.css` | “Infra宝典”封面 |
| `template.html`、`quick-template.html`、`book.css`、`quick.css`、`reader.js`、`quick.js` | 正文和速查界面 |
| `.github/workflows/pages.yml` | 推送 `main` 后构建并发布 GitHub Pages |

构建产物保存在 `dist/`，由 GitHub Actions 生成并上传到 Pages，不提交到源码分支。图片的逐项出处和许可随构建产物中的 `illustration-notices.txt` 一起发布。
