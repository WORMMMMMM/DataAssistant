"""
LLM 客户端：封装 GLM API（OpenAI 兼容接口）
"""
from typing import List, Dict, Optional
from openai import OpenAI
import config


class LLMClient:
    """GLM API 客户端"""
    
    def __init__(
        self,
        api_key: str = config.GLM_API_KEY,
        base_url: str = config.GLM_BASE_URL,
        model: str = config.GLM_MODEL
    ):
        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = config.LLM_TEMPERATURE,
        max_tokens: int = config.LLM_MAX_TOKENS
    ) -> str:
        """
        调用 GLM 聊天接口
        
        Args:
            messages: 消息列表 [{"role": "system/user/assistant", "content": "..."}]
            temperature: 温度参数
            max_tokens: 最大输出 token 数
            
        Returns:
            助手回复内容
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            print(f"[LLM] 调用失败: {e}")
            raise
    
    def simple_chat(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        temperature: float = config.LLM_TEMPERATURE
    ) -> str:
        """
        简单聊天（单轮）
        
        Args:
            user_message: 用户消息
            system_prompt: 系统提示（可选）
            temperature: 温度
            
        Returns:
            助手回复
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_message})
        
        return self.chat(messages, temperature=temperature)


# 单例（延迟初始化，因为需要 API Key）
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """获取 LLM 客户端单例"""
    global _llm_client
    if _llm_client is None:
        if not config.GLM_API_KEY:
            raise ValueError("请设置 GLM_API_KEY 环境变量")
        _llm_client = LLMClient()
    return _llm_client

