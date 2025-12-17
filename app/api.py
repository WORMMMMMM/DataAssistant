"""
FastAPI 路由
"""
import shutil
from pathlib import Path
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from app.models import (
    Document, ChatRequest, ChatResponse, DocumentResponse, 
    UploadResponse, Answer, Evidence
)
from app.doc_parser import parser
from app.chunker import chunker
from app.indexer import indexer
from app.answerer import answerer
import config

app = FastAPI(
    title="DataAssistant",
    description="基于 RAG 的文档问答系统",
    version="0.1.0"
)


# =============================================================================
# 文档管理 API
# =============================================================================

@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    上传文档
    
    支持格式：PDF, DOCX
    上传后会在后台建立索引
    """
    # 检查文件格式
    filename = file.filename or "unknown"
    suffix = Path(filename).suffix.lower()
    
    if suffix not in [".pdf", ".docx", ".doc"]:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {suffix}，请上传 PDF 或 DOCX"
        )
    
    # 创建文档记录
    doc = Document(filename=filename, status="processing")
    
    # 保存文件
    file_path = config.UPLOAD_DIR / f"{doc.id}_{filename}"
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    # 立即加入文档列表（状态为 processing）
    indexer.documents.append(doc)
    indexer._save()
    
    # 后台处理索引
    background_tasks.add_task(process_document, doc, file_path)
    
    return UploadResponse(
        doc_id=doc.id,
        filename=filename,
        message="文件已上传，正在后台建立索引..."
    )


def process_document(doc: Document, file_path: Path):
    """后台处理：解析文档并建立索引"""
    try:
        # 1. 解析文档
        pages = parser.parse(file_path)
        doc.page_count = len(pages)
        
        # 2. 分块
        chunks = chunker.chunk_document(pages, doc.id, doc.filename)
        
        # 3. 建立索引（会更新文档状态为 ready）
        # 注意：文档已经在列表中了，add_document 会找到并更新它
        if not chunks:
            doc.status = "error"
            doc.error_msg = "无法提取有效文本"
            indexer._save()
        else:
            # 先更新文档对象
            for i, d in enumerate(indexer.documents):
                if d.id == doc.id:
                    indexer.documents[i] = doc
                    break
            
            # 再建立索引
            indexer.add_document(doc, chunks)
        
        print(f"[API] 文档处理完成: {doc.filename}, {doc.page_count}页, {len(chunks) if chunks else 0}块")
        
    except Exception as e:
        print(f"[API] 文档处理失败: {doc.filename}, 错误: {e}")
        # 更新已存在文档的状态
        for i, d in enumerate(indexer.documents):
            if d.id == doc.id:
                indexer.documents[i].status = "error"
                indexer.documents[i].error_msg = str(e)
                break
        indexer._save()


@app.get("/api/documents", response_model=List[DocumentResponse])
async def list_documents():
    """获取所有文档列表"""
    docs = indexer.get_all_documents()
    return [DocumentResponse(
        id=d.id,
        filename=d.filename,
        upload_time=d.upload_time,
        status=d.status,
        page_count=d.page_count,
        chunk_count=d.chunk_count,
        error_msg=d.error_msg
    ) for d in docs]


@app.get("/api/documents/{doc_id}", response_model=DocumentResponse)
async def get_document(doc_id: str):
    """获取单个文档信息"""
    doc = indexer.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        upload_time=doc.upload_time,
        status=doc.status,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        error_msg=doc.error_msg
    )


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """删除文档及其索引"""
    success = indexer.remove_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    # 删除原始文件
    for f in config.UPLOAD_DIR.glob(f"{doc_id}_*"):
        f.unlink()
    
    return {"message": "文档已删除"}


# =============================================================================
# 问答 API
# =============================================================================

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    问答接口
    
    根据用户问题，从已索引的文档中检索相关内容，
    并生成带引用的回答。
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    
    try:
        answer, retrieval_time, generation_time = answerer.answer(
            question=request.question,
            doc_ids=request.doc_ids
        )
        
        return ChatResponse(
            answer=answer,
            retrieval_time_ms=retrieval_time,
            generation_time_ms=generation_time
        )
    except ValueError as e:
        # API Key 未配置等
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        print(f"[API] 问答失败: {e}")
        raise HTTPException(status_code=500, detail=f"问答处理失败: {str(e)}")


@app.get("/api/evidence/{chunk_id}")
async def get_evidence(chunk_id: str):
    """获取单条证据详情"""
    chunk = indexer.get_chunk_by_id(chunk_id)
    if not chunk:
        raise HTTPException(status_code=404, detail="证据不存在")
    
    return {
        "chunk_id": chunk.id,
        "doc_id": chunk.doc_id,
        "doc_name": chunk.doc_name,
        "page": chunk.page,
        "text": chunk.text,
        "section": chunk.section
    }


# =============================================================================
# 健康检查
# =============================================================================

@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {
        "status": "ok",
        "documents": len(indexer.documents),
        "chunks": len(indexer.chunks),
        "index_ready": not indexer.is_empty
    }


# =============================================================================
# 静态文件（前端）
# =============================================================================

# 挂载前端静态文件
frontend_dir = config.BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/")
async def root():
    """返回前端页面"""
    index_path = frontend_dir / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "DataAssistant API", "docs": "/docs"}

