from langchain_openai import ChatOpenAI

from src.config import config


def get_chat_model(temperature: float = 0, model_name: str = "o3") -> ChatOpenAI:
    """
    Initialize and return a ChatOpenAI model with specified parameters.
    """
    chat_model = ChatOpenAI(
        model=model_name,
        # temperature=temperature,
        openai_api_key=config.LLM_API_KEY
    )
    return chat_model