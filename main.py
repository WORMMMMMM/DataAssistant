"""
DataAssistant 启动入口
"""
import uvicorn
import config

if __name__ == "__main__":
    print("=" * 60)
    print("  DataAssistant - 基于 RAG 的文档问答系统")
    print("=" * 60)
    print(f"  访问地址: http://localhost:{config.PORT}")
    print(f"  API 文档: http://localhost:{config.PORT}/docs")
    print("=" * 60)
    
    uvicorn.run(
        "app.api:app",
        host=config.HOST,
        port=config.PORT,
        reload=True  # 开发模式：代码变更自动重载
    )

