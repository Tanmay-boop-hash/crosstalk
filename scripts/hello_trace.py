import os

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=os.environ["RAPID_ROUTER_MODEL"],
    api_key=os.environ["RAPID_ROUTER_KEY"],
    base_url=os.environ["RAPID_ROUTER_BASE_URL"],
    max_tokens=100,
)
print(llm.invoke("Greet and say namaste. Introduce yourself in one line.").content)
