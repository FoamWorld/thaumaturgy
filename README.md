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

算法的核心是训练得到 128 维词向量。运行时可用向量做点积／最近邻等，支持属性行为。

使用的语料来自 [Project Gutenberg](https://www.gutenberg.org/ebooks/subjects/search/?query=occultism) 提供的英语纯文本。

训练流水线为：
1. `prepare_corpus.py` 截取正文区间，做小写与非字母数字切分，合成 `resources/build/corpus.txt`
2. `run_pipeline.py` 在语料上拟合 gensim FastText，得到 `resources/build/gensim_fasttext.model`
3. `export_word_vectors.py` 写入 `backend/data/embeddings.w2v`

后端默认从 `backend/data/embeddings.w2v` 载入词向量；可用 `WORD_VECTOR_DATA_DIR` 覆盖所在目录。

### 后端
提供的重要 API 如下：

| 方法 | 路径 | 描述 |
| :-: | :-: | :-: |
| GET | `/health` | 健康检查 |
| POST | `/simulate` | 传入 `sigilTree` 与 `targetInput` 模拟结果 |

在数据中，法阵是一个树结构。计算时依次序使算子生效。

### 前端
提供了画布，可以拖拽模块来编辑法阵。
