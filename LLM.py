from open_ai import client

response = client.responses.create(
    model="qwen4-35b-a3b",
    input="什么是AI",
    stream=True,  # 开启流式输出
    extra_body={
        "enable_thinking": True,  # 启用思考模式
    }
)

def generate_response():
    for item in response:
        if item.type == "response.output_text.delta":
            yield item.delta