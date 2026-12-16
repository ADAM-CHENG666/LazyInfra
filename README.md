# Infra宝典 · 大模型基础设施教程

**[在线阅读](https://lazyagi.github.io/LazyInfra/) · [全书目录](contents.md) · [知识速查](https://lazyagi.github.io/LazyInfra/quick.html#quick) · [知识问答](https://lazyagi.github.io/LazyInfra/faq.html)**

模型学过一次「天气很好」后，为什么更有把握猜出「天气」后面的「很」？

这本中文教程从[第 1 章的手算示例](https://lazyagi.github.io/LazyInfra/foundations.html)讲起，带你了解大模型基础设施（AI Infra）。先算清一次训练怎样改变模型，再看多张 GPU 怎样分担计算和存储。到了推理阶段，跟踪一条请求，看看从用户提问到收到回答，时间都花在哪里。

## 课程架构

全书共 **7 篇、25 章**，第 5 章另有 **6 个模型家族案例**。沿箭头看各篇怎样衔接。读完基础篇后，可按需选读第 2–4 篇，再结合推理或训练任务，学习怎样定位瓶颈、验证优化效果。

[![课程架构图。第 1 篇打基础，第 2 至 4 篇分别讲模型架构、分布式和算子，第 5、6 篇讲推理服务与训练范式，第 7 篇将这些方法用于系统调优和新模型接入。](figures/course-map.svg)](https://lazyagi.github.io/LazyInfra/#course-map)

[交互式课程图](https://lazyagi.github.io/LazyInfra/#course-map) · [SVG 原图](figures/course-map.svg)

在交互图中，点篇名展开每章要点，点章名进入正文。选择「专家并行」「推理缓存」或「在线采样」，可以高亮下表对应的跨篇连线。

### 按问题选读

| 想弄清的问题 | 先看 | 再看 |
| --- | --- | --- |
| 模型选中了专家，数据该发到哪张卡？ | [§3.1 怎样选择专家](https://lazyagi.github.io/LazyInfra/moe.html#topic-3-1) | [§9.2 怎样跨卡派发与回传](https://lazyagi.github.io/LazyInfra/expert-parallel.html#topic-9-2) |
| 生成下一段文字时，哪些历史计算可以复用？ | [§4.1 怎样共享与压缩缓存](https://lazyagi.github.io/LazyInfra/attention-variants.html#topic-4-1) | [§15.2 缓存怎样生成、复用与交接](https://lazyagi.github.io/LazyInfra/generation.html#topic-15-2) |
| 一次对话怎样变成训练数据？ | [§15.1 一条请求怎样生成回答](https://lazyagi.github.io/LazyInfra/generation.html#topic-15-1) | [§20.1 怎样采集多轮交互轨迹](https://lazyagi.github.io/LazyInfra/agent-rollout.html#topic-20-1) |

在网页版，左侧「篇章目录」用来换章节，右侧「本页目录」用来定位小节。按 `/` 搜索知识点，点击插图后可拖动或用滚轮缩放。右上角的月亮和太阳图标可切换明暗主题。

## 跑一次参数更新

在仓库根目录运行[第 1 章的示例](labs/first_update.py)。只用 Python 标准库，普通电脑就能跑。

```bash
python labs/first_update.py
```

给定「天气」，模型要在「很」和「冷」中二选一。这条样本的正确答案是「很」。观察输出中的权重 `w` 和模型选「很」的概率 `P(很)`。

| 步骤 | 权重 | 观察结果 |
| --- | --- | --- |
| 第一次预测 | 0 | 两个词的概率各为 50% |
| 求出梯度 | 0 | 梯度为 −0.5，权重还没变 |
| 更新后再预测 | 0.1 | 「很」的概率升到 52.5%，损失从 0.6931 降到 0.6444 |

**求梯度和改权重是两个步骤。** 对照[第 1 章的推导](chapters/foundations.md)，用学习率 0.2 手算一次，就能核对 `0 − 0.2 × (−0.5) = 0.1`。接下来可以用[附录 A 的对照实验](chapters/labs.md)检验同一批样本分到两张卡后，更新结果是否一致。

## 本地阅读与构建

要离线阅读当前版本或预览自己的修改，在仓库根目录运行以下命令。建议使用与自动构建一致的 Python 3.12 和 Node.js 22。

```bash
python -m pip install -r requirements.txt
npm ci
python build.py
```

构建后双击 **`dist/index.html`** 即可阅读，公式、搜索和速查都能离线使用。修改章节后重新运行 `python build.py`，再刷新页面。复制站点时请保留整个 `dist/` 目录，Git 会忽略这个目录。

**开发预览包**对应各次构建的 `dev` 分支，内容和功能可能落后于 `main`。需要查看开发版时，登录 GitHub，在 [dev 预览工作流](https://github.com/LazyAGI/LazyInfra/actions/workflows/pages-preview.yml)中选择一次仍有附件的成功构建，下载并解压 `lazyinfra-dev-preview`，打开其中的 `index.html`。

## 维护指南

| 要修改的内容 | 对应文件 |
| --- | --- |
| 课程简介、篇章顺序、案例归属 | [contents.md](contents.md)，封面和全书目录共用 |
| 章节、模型案例与附录 | [chapters/](chapters/)，每页一份 Markdown，含[附录 A](chapters/labs.md) 和[附录 R](chapters/reference.md) |
| 术语和算子计算量 | [术语表](content/glossary.md) · [算子计算量表](content/operator-reference.md) |
| 插图、图注与许可 | [figures/](figures/) 存放直接引用的插图，[illustrations/](illustrations/) 存放插图资源和配置 |
| 实验脚本与数据 | [labs/](labs/) |
| 课程架构与跨篇连线 | [封面交互图](lazyinfra/cover.py) · [README 架构图](figures/course-map.svg) |
| 构建、公式渲染与旧书签 | [构建入口](build.py) · [构建模块](lazyinfra/) · [旧链接映射](web/legacy-links.json) |
| 页面布局、样式与交互 | [页面模板](web/templates/) · [样式与脚本](web/assets/) |
| 构建与发布 | [main 发布正式站点](.github/workflows/pages.yml) · [dev 生成预览包](.github/workflows/pages-preview.yml) |

<details>
<summary>如何在正文指定位置插入带编号的图？</summary>

以[第 17 章](chapters/pretraining.md)为例，将图片放到 `figures/`，在章节的目标段落后引用一次。

```markdown
[![预训练与持续预训练的流程](../figures/training-workflow.svg)](../figures/training-workflow.svg)
```

在[对应的插图配置](illustrations/pretraining.json)中填写章节、文件名、图注、来源和锚点，设置 `"placement": "markdown"` 和 `"directory": "figures"`。构建时会在引用位置生成编号插图。引用图片的来源与许可汇总在 [illustration-notices.txt](https://lazyagi.github.io/LazyInfra/illustration-notices.txt)。

[§5.1](chapters/model-variants.md) 的配图保留在 `illustrations/assets/`，Markdown 引用路径为 `../illustrations/assets/name.svg`（或 `.png`）。对应配置同样使用 `"placement": "markdown"`，资源目录采用默认值 `illustrations/assets`；图注、来源、图片锚点和编号仍由插图配置生成。

</details>
