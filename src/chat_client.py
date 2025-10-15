from openai import OpenAI
from typing import Dict, List


class ChatClient:
    def __init__(
        self, base_url: str = "http://localhost:11434/v1", api_key: str = "ollama"
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def chat_completion(self, model: str, messages: List[Dict[str, str]], **kwargs):
        return self.client.chat.completions.create(
            model=model, messages=messages, **kwargs
        )

    def simple_query(self, model: str, prompt: str, **kwargs):
        messages = [{"role": "user", "content": prompt}]
        return self.chat_completion(model=model, messages=messages, **kwargs)

    def build_conversation(self, initial_prompt: str = None) -> List[Dict[str, str]]:
        if initial_prompt:
            return [{"role": "user", "content": initial_prompt}]
        return []

    def add_user_message(
        self, conversation: List[Dict[str, str]], message: str
    ) -> List[Dict[str, str]]:
        conversation.append({"role": "user", "content": message})
        return conversation

    def add_assistant_message(
        self, conversation: List[Dict[str, str]], message: str
    ) -> List[Dict[str, str]]:
        conversation.append({"role": "assistant", "content": message})
        return conversation

    def get_response_text(self, response) -> str:
        return response.choices[0].message.content

    def continue_conversation(
        self,
        conversation: List[Dict[str, str]],
        model: str,
        user_message: str,
        **kwargs,
    ):
        self.add_user_message(conversation, user_message)
        response = self.chat_completion(model=model, messages=conversation, **kwargs)
        assistant_message = self.get_response_text(response)
        self.add_assistant_message(conversation, assistant_message)
        return response, conversation
