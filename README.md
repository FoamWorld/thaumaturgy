# Thaumaturgy | 奇术
## 开发
需预先安装 [Node.js](https://nodejs.org/).

```bash
npm install
npm run dev:backend
```

然后使用 <http://localhost:8787/> 访问，可直接编辑页面上的请求 JSON（与画布互不自动回填）。

## 项目结构
### 训练
> In the beginning was the Word.

算法的核心是使用词向量。

使用的语料来自 [Project Gutenberg](https://www.gutenberg.org/ebooks/subjects/search/?query=occultism).

### 后端
提供的重要 API 如下：

| 方法 | 路径 | 描述 |
| :-: | :-: | :-: |
| GET | `/health` | 健康检查 |
| POST | `/simulate` | 传入 `sigilTree` 与 `targetInput` 模拟结果 |

在数据中，法阵是一个树结构。计算时依次序使算子生效。

### 前端
提供了画布，可以拖拽模块来编辑法阵。
