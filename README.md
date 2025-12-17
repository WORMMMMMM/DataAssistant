# DataAssistant - 基于 RAG 的文档问答系统

基于 RAG（检索增强生成）的文档问答系统，支持上传 PDF/DOCX 文档，通过混合检索（向量 + BM25）找到相关内容，并使用 GLM 生成带引用的精准回答。

## 特性

- 📄 **多格式支持**：PDF、DOCX 文档解析
- 🔍 **混合检索**：向量语义检索 + BM25 关键词检索，互补优势
- 📎 **引用溯源**：每个结论都标注文档名和页码，可审计
- 🏠 **本地 Embedding**：使用 bge-m3 模型，文档内容不出本地
- 🤖 **GLM 生成**：调用智谱 GLM API 生成高质量回答
- 🌐 **Web 界面**：简洁的聊天式交互界面

## 快速开始

### 1. 安装依赖

```bash
cd DataAssistant
pip install -r requirements.txt
```

> 首次运行时会自动下载 Embedding 模型（约 1-2GB）

### 2. 配置环境变量

创建 `.env` 文件：

```bash
# GLM API 配置（必填）
GLM_API_KEY=your_glm_api_key_here
GLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4/
GLM_MODEL=glm-4-flash

# Embedding 模型（可选，默认 bge-m3）
EMBEDDING_MODEL=BAAI/bge-m3

# 服务配置（可选）
HOST=0.0.0.0
PORT=8000
```

### 3. 启动服务

```bash
python main.py
```

访问 http://localhost:8000 即可使用。

## 使用方法

1. **上传文档**：点击左侧「上传文档」按钮，选择 PDF 或 DOCX 文件
2. **等待索引**：文档会在后台自动解析和建立索引，状态变为「就绪」后可用
3. **提问**：在右侧输入框输入问题，系统会检索相关内容并生成回答
4. **查看引用**：点击回答下方的引用标签，可展开查看证据原文

## 架构说明

```
用户问题
    ↓
┌─────────────────────────┐
│ 混合检索                 │
│ ├─ 向量检索（语义）      │
│ └─ BM25（关键词）        │
└─────────────────────────┘
    ↓ Top-K 证据
┌─────────────────────────┐
│ GLM 生成回答             │
│ （强制基于证据、带引用）  │
└─────────────────────────┘
    ↓
带引用的精准回答
```

## 目录结构

```
DataAssistant/
├── main.py              # 启动入口
├── config.py            # 配置文件
├── requirements.txt     # 依赖
├── app/
│   ├── api.py           # FastAPI 路由
│   ├── doc_parser.py    # 文档解析（PDF/DOCX）
│   ├── chunker.py       # 文本分块
│   ├── indexer.py       # 向量 + BM25 索引
│   ├── retriever.py     # 混合检索
│   ├── llm_client.py    # GLM API 客户端
│   ├── answerer.py      # 问答生成
│   └── models.py        # 数据模型
├── frontend/
│   └── index.html       # Web 界面
└── data/                # 运行时数据
    ├── uploads/         # 上传的原始文档
    ├── index/           # 索引文件
    └── db.sqlite        # 元数据
```

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/upload` | POST | 上传文档 |
| `/api/documents` | GET | 获取文档列表 |
| `/api/documents/{id}` | DELETE | 删除文档 |
| `/api/chat` | POST | 问答 |
| `/api/health` | GET | 健康检查 |

详细 API 文档访问：http://localhost:8000/docs

## 配置说明

在 `config.py` 中可调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE` | 400 | 分块目标字数 |
| `CHUNK_OVERLAP` | 50 | 块间重叠字数 |
| `RETRIEVAL_TOP_K` | 5 | 返回的证据数量 |
| `HYBRID_ALPHA` | 0.5 | 向量分数权重 |
| `HYBRID_BETA` | 0.5 | BM25 分数权重 |
| `LLM_TEMPERATURE` | 0.2 | 生成温度（越低越稳定） |

## 常见问题

### Q: 首次启动很慢？
A: 首次运行会下载 Embedding 模型（约 1-2GB），请耐心等待。

### Q: 如何提高检索准确性？
A: 
- 调整 `CHUNK_SIZE` 和 `CHUNK_OVERLAP`
- 增加 `RETRIEVAL_TOP_K`
- 调整 `HYBRID_ALPHA` 和 `HYBRID_BETA` 的比例

### Q: 支持扫描版 PDF 吗？
A: 当前版本仅支持可选中文字的 PDF。扫描版需要 OCR，后续版本会支持。

## License

MIT

