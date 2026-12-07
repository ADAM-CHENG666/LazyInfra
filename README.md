# Infra宝典

大模型基础设施教程。七篇、25 章从一次参数更新讲到模型架构、分布式、GPU 内核、推理服务、训练范式和工程验收。第 5 章另有六个模型家族案例。

阅读入口：[Markdown 全书目录](contents.md) · [LazyInfra GitHub Pages](https://lazyagi.github.io/LazyInfra/)

## 本地阅读

在仓库目录中用 Python 3.12+ 和 Node.js 22+ 构建。

```bash
python -m pip install -r requirements.txt
npm ci
python build.py
```

构建完成后，在文件资源管理器里双击 **`dist/index.html`**。封面、全书目录、章节、公式、搜索和速查都可通过 `file://` 阅读。若把网站复制到其他目录或设备，请一起复制整个 `dist/` 文件夹，页面会从同一目录加载资源。

同一份 `dist/` 由 GitHub Actions 上传到 Pages，适用于仓库子路径 `/LazyInfra/`。构建产物由工作流生成，源码分支存放 Markdown、资源与模板。

## 代码结构

| 路径 | 用途 |
| --- | --- |
| `contents.md` | 封面和全书目录共用的课程简介、篇章顺序与案例入口 |
| `chapters/` | 每章一份 Markdown，模型家族案例和两份附录独立成页 |
| `content/` | 术语索引与算子计算量表的 Markdown 源文件 |
| `illustrations/` | 随正文插入的图片、放置位置、来源与许可 |
| `figures/` | Markdown 直接引用的流程图及封面插图 |
| `labs/` | 教程中的小实验与示例数据 |
| `build.py` | 本地构建和 GitHub Actions 共用的命令入口 |
| `lazyinfra/` | Python 构建代码，包含目录解析、Markdown 与公式渲染、插图、速查和产物写入 |
| `web/templates/`、`web/assets/` | 封面、正文、速查使用的 HTML、CSS 和浏览器 JavaScript |
| `web/legacy-links.json` | 改版前的章节及插图书签映射 |
| `.github/workflows/pages.yml` | 推送 `main` 后构建并发布 GitHub Pages |

构建先生成完整站点，再更新 `dist/`。图片的逐项出处和许可随站点中的 `illustration-notices.txt` 一起发布。
