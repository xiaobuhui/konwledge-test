from langchain_openai import ChatOpenAI

from config.lm_config import lm_config
# 一个单例风格的获取函数：按「模型名 + json 标记」做缓存，
# 相同参数多次调用时，只会在第一次新建大模型客户端，后面直接复用。

#全局字典，缓存已经创建好的客户端对象。
_llm_client_cache = {}

def get_llm_client(model: str | None = None, json_model: bool = False):
    m = model or lm_config.llm_model
    #用元组做缓存的键：同一个模型 + 同一个json标记，算同一种客户端。
    key = (m, json_model)

    #先查缓存：如果之前已经创建过这个组合的 client，直接返回缓存里的，不再新建。
    if key in _llm_client_cache:
        return _llm_client_cache[key]

    #根据json_model参数，设置模型_kwargs,决定是否开启json_object格式。
    model_kwargs = {}
    if json_model:
        model_kwargs["response_format"] = {"type": "json_object"}

    # 返回模型
    client = ChatOpenAI(
        model=m,
        temperature=lm_config.llm_temperature,
        base_url=lm_config.base_url,
        api_key=lm_config.api_key,
        model_kwargs=model_kwargs,
    )

    #刚新建好的 client 放到缓存字典里，下次再来拿就不用重复构造了，
    # 然后返回这个客户端给调用方。
    _llm_client_cache[key] = client
    return client

if __name__ == "__main__":
    client = get_llm_client()
    invoke = client.invoke("你好，请问你是谁？")
    print(invoke)
